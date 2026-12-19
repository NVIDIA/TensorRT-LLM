# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from enum import IntFlag, auto
from typing import Dict, FrozenSet, Iterable, Optional, Tuple

from strenum import StrEnum

from .._errors import UnsupportedError
from .._utils import BaseEnumMeta


class QuantAlgo(StrEnum, metaclass=BaseEnumMeta):
    W8A16 = auto()
    W4A16 = auto()
    W4A16_AWQ = auto()
    W4A8_AWQ = auto()
    W8A16_GPTQ = auto()
    W4A16_GPTQ = auto()
    W8A8_SQ_PER_CHANNEL = auto()
    W8A8_SQ_PER_TENSOR_PLUGIN = auto()
    W8A8_SQ_PER_CHANNEL_PER_TOKEN_PLUGIN = auto()
    W8A8_SQ_PER_CHANNEL_PER_TENSOR_PLUGIN = auto()
    W8A8_SQ_PER_TENSOR_PER_TOKEN_PLUGIN = auto()
    W4A8_QSERVE_PER_GROUP = auto()
    W4A8_QSERVE_PER_CHANNEL = auto()
    FP8 = auto()
    FP8_PER_CHANNEL_PER_TOKEN = auto()
    FP8_BLOCK_SCALES = auto()
    INT8 = auto()
    MIXED_PRECISION = auto()
    NVFP4 = auto()
    W4A8_NVFP4_FP8 = auto()
    W4A8_MXFP4_FP8 = auto()
    W4A8_MXFP4_MXFP8 = auto()
    W4A16_MXFP4 = auto()
    MXFP8 = auto()
    W4A16_NVFP4 = auto()
    NVFP4_AWQ = auto()
    NVFP4_ARC = auto()
    NVFP4_PLUS = auto()
    NO_QUANT = auto()

    @classmethod
    def _missing_(cls, value):
        # An unknown name, e.g. from a checkpoint quantized with a newer format.
        # UnsupportedError is a ValueError, which Enum raises by default.
        raise UnsupportedError(
            f"{value!r} is not a valid {cls.__qualname__}",
            hint="Upgrade TensorRT-LLM, or use a quantization format that this "
            "version supports.")


QUANT_ALGO_LIST = list(set(QuantAlgo) - {QuantAlgo.INT8})
KV_CACHE_QUANT_ALGO_LIST = [QuantAlgo.FP8, QuantAlgo.INT8, QuantAlgo.NVFP4]
W8A8_SQ_PLUGIN_LIST = [
    QuantAlgo.W8A8_SQ_PER_TENSOR_PLUGIN,
    QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN_PLUGIN,
    QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TENSOR_PLUGIN,
    QuantAlgo.W8A8_SQ_PER_TENSOR_PER_TOKEN_PLUGIN,
]
MODELOPT_FLOW_QUANTIZATIONS = {
    QuantAlgo.W4A16_AWQ, QuantAlgo.FP8, QuantAlgo.W8A8_SQ_PER_CHANNEL,
    QuantAlgo.W4A8_AWQ
}


class QuantMode(IntFlag):
    # [WARNING] KEEP BELOW DEFINITION IN SYNC WITH cpp/tensorrt_llm/common/quantization.h

    # The weights are quantized to 4 bits.
    INT4_WEIGHTS = auto()
    # The weights are quantized to 8 bits.
    INT8_WEIGHTS = auto()
    # The activations are quantized.
    ACTIVATIONS = auto()
    # The method uses one scaling factor per channel. It's pre-computed (static) from the weights.
    PER_CHANNEL = auto()
    # The method uses one scaling factor per token. It's computed on-the-fly.
    PER_TOKEN = auto()
    # The method uses one scaling factor per group. It's pre-computed (static) from the weights.
    PER_GROUP = auto()
    # The KV cache is quantized in INT8.
    INT8_KV_CACHE = auto()
    # The KV cache is quantized in FP8.
    FP8_KV_CACHE = auto()
    # FP8 QDQ
    FP8_QDQ = auto()
    # FP8 rowwise
    FP8_ROWWISE = auto()
    # FP8 block scales for Deepseek
    FP8_1x128_128x128 = auto()
    # W4A8 qserve
    W4A8_QSERVE = auto()
    # FP4
    NVFP4 = auto()
    NVFP4_KV_CACHE = auto()
    # W4A8 NVFP4
    W4A8_NVFP4_FP8 = auto()
    # W4A8 MXFP4
    W4A8_MXFP4_FP8 = auto()
    W4A8_MXFP4_MXFP8 = auto()
    W4A16_MXFP4 = auto()
    # MXFP8 weights (e4m3 + UE8M0 1x32 block scales) with MXFP8 dynamic activations (W8A8).
    MXFP8 = auto()
    # E2M1 weights and dynamic activations with UE5M3 1x32 block scales and no
    # per-tensor scale (W4A4).
    NVFP4_PLUS = auto()

    # The smallest power-of-two that is not used by a flag. Do not call auto() after that line.
    COUNT = auto()

    # Bitmask to detect if weights, activations or both are quantized.
    WEIGHTS_AND_ACTIVATIONS = INT4_WEIGHTS | INT8_WEIGHTS | ACTIVATIONS
    # The mask of all valid flags.
    VALID_FLAGS = COUNT - 1

    def __deepcopy__(self, memo):
        return self

    # All the bits set? You can restrict the test to the bits indicated by "mask".
    def _all(self, bits, mask=VALID_FLAGS):
        return (self._value_ & int(mask)) == int(bits)

    # Is one of the bits of the mask set?
    def _any(self, bits):
        return (self._value_ & int(bits)) != 0

    def is_int8_weight_only(self):
        return self._all(self.INT8_WEIGHTS, self.WEIGHTS_AND_ACTIVATIONS)

    def is_int4_weight_only(self):
        return self._all(self.INT4_WEIGHTS, self.WEIGHTS_AND_ACTIVATIONS)

    def is_weight_only(self):
        return self.is_int4_weight_only() or self.is_int8_weight_only()

    def is_int8_weight_only_per_group(self):
        return self.is_int8_weight_only() and self._any(self.PER_GROUP)

    # TODO: Using the current flags cannot distinguish between w4aFP8 AWQ and w4a8 QServe.
    def is_qserve_w4a8(self):
        return self._any(self.W4A8_QSERVE)

    def is_int4_weight_only_per_group(self):
        return self.is_int4_weight_only() and self._any(self.PER_GROUP)

    def has_act_and_weight_quant(self):
        return self._all(_INT8_ACT_AND_WEIGHT_MASK,
                         self.WEIGHTS_AND_ACTIVATIONS)

    def has_act_or_weight_quant(self):
        return (self._value_ & _ACT_OR_WEIGHT_QUANT_MASK) != 0

    def has_per_token_dynamic_scaling(self):
        return self._any(self.PER_TOKEN)

    def has_fp8_block_scales(self):
        return self._any(self.FP8_1x128_128x128)

    def has_act_static_scaling(self):
        return not self.has_per_token_dynamic_scaling(
        ) and not self.has_fp8_rowwise()

    def has_per_channel_scaling(self):
        return self._any(self.PER_CHANNEL)

    def has_per_group_scaling(self):
        return self._any(self.PER_GROUP)

    def has_int8_kv_cache(self):
        return self._any(self.INT8_KV_CACHE)

    def has_fp8_kv_cache(self):
        return self._any(self.FP8_KV_CACHE)

    def has_fp4_kv_cache(self):
        return self._any(self.NVFP4_KV_CACHE)

    def has_kv_cache_quant(self):
        return (self._value_ & _KV_CACHE_QUANT_MASK) != 0

    def has_fp8_qdq(self):
        return self._any(self.FP8_QDQ)

    def has_fp8_rowwise(self):
        return self._any(self.FP8_ROWWISE)

    def has_nvfp4(self):
        return self._any(self.NVFP4)

    def has_w4a8_nvfp4_fp8(self):
        return self._any(self.W4A8_NVFP4_FP8)

    def has_w4a8_mxfp4_fp8(self):
        return self._any(self.W4A8_MXFP4_FP8)

    def has_w4a8_mxfp4_mxfp8(self):
        return self._any(self.W4A8_MXFP4_MXFP8)

    def has_w4a16_mxfp4(self):
        return self._any(self.W4A16_MXFP4)

    def has_mxfp8(self):
        return self._any(self.MXFP8)

    def has_nvfp4_plus(self):
        return self._any(self.NVFP4_PLUS)

    def has_mxfp4(self):
        return (self._value_ & _MXFP4_MASK) != 0

    def has_weight_quant(self):
        return (self._value_ & _WEIGHT_QUANT_MASK) != 0

    def has_any_quant(self, exclude_kv_cache: bool = False):
        mask = _ANY_QUANT_NO_KV_MASK if exclude_kv_cache else _ANY_QUANT_MASK
        return (self._value_ & mask) != 0

    def set_int8_kv_cache(self):
        return self | self.INT8_KV_CACHE

    def set_fp8_kv_cache(self):
        return self | self.FP8_KV_CACHE

    def set_fp4_kv_cache(self):
        return self | self.NVFP4_KV_CACHE

    def set_fp8_qdq(self):
        return self | self.FP8_QDQ

    def set_fp8_rowwise(self):
        return self | self.FP8_ROWWISE | self.PER_TOKEN | self.PER_CHANNEL

    @staticmethod
    def from_description(quantize_weights=False,
                         quantize_activations=False,
                         per_token=False,
                         per_channel=False,
                         per_group=False,
                         use_int4_weights=False,
                         use_int8_kv_cache=False,
                         use_fp8_kv_cache=False,
                         use_fp8_qdq=False,
                         use_fp8_block_scales=False,
                         use_fp8_rowwise=False,
                         use_nvfp4=False,
                         use_w4a8_nvfp4_fp8=False,
                         use_w4a8_qserve=False,
                         use_w4a8_mxfp4_fp8=False,
                         use_w4a8_mxfp4_mxfp8=False,
                         use_w4a16_mxfp4=False,
                         use_mxfp8=False,
                         use_nvfp4_plus=False):

        def raise_error():
            raise ValueError(f"Unsupported combination of QuantMode args: "
                             f"{quantize_weights=}, "
                             f"{quantize_activations=}, "
                             f"{per_token=}, "
                             f"{per_channel=}, "
                             f"{per_group=}, "
                             f"{use_int4_weights=}, "
                             f"{use_int8_kv_cache=}, "
                             f"{use_fp8_kv_cache=}, "
                             f"{use_fp8_qdq=}, "
                             f"{use_fp8_block_scales=}, "
                             f"{use_fp8_rowwise=}, "
                             f"{use_nvfp4=}, "
                             f"{use_w4a8_qserve=}, "
                             f"{use_w4a8_mxfp4_fp8=}, "
                             f"{use_w4a8_mxfp4_mxfp8=}, "
                             f"{use_w4a16_mxfp4=}, "
                             f"{use_mxfp8=}, "
                             f"{use_nvfp4_plus=}")

        # We must quantize weights when we quantize activations.
        if quantize_activations and not quantize_weights:
            raise_error()

        # If we set per_token or per_channel, we must quantize both weights and activations.
        if (per_token or per_channel) and not (quantize_weights
                                               and quantize_activations):
            raise_error()

        mode = QuantMode(0)

        # Do we quantize the weights - if so, do we use INT4 or INT8?
        if quantize_weights and use_int4_weights:
            mode = mode | QuantMode.INT4_WEIGHTS
        elif quantize_weights:
            mode = mode | QuantMode.INT8_WEIGHTS

        # Do we quantize the activations?
        if quantize_activations:
            mode = mode | QuantMode.ACTIVATIONS

        # Per-channel/per-token/per-group additional flags.
        if per_channel:
            mode = mode | QuantMode.PER_CHANNEL
        if per_token:
            mode = mode | QuantMode.PER_TOKEN
        if per_group:
            mode = mode | QuantMode.PER_GROUP

        # Int8 KV cache
        if use_int8_kv_cache:
            mode = mode | QuantMode.INT8_KV_CACHE

        # FP8 KV cache
        if use_fp8_kv_cache:
            mode = mode | QuantMode.FP8_KV_CACHE

        if use_fp8_qdq:
            mode = mode | QuantMode.FP8_QDQ

        if use_fp8_rowwise:
            mode = mode | QuantMode.FP8_ROWWISE | QuantMode.PER_TOKEN | QuantMode.PER_CHANNEL

        if use_fp8_block_scales:
            mode = mode | QuantMode.FP8_1x128_128x128

        if use_nvfp4:
            mode = mode | QuantMode.NVFP4

        if use_w4a8_nvfp4_fp8:
            mode = mode | QuantMode.W4A8_NVFP4_FP8

        # W4A8 QServe
        if use_w4a8_qserve:
            mode = mode | QuantMode.W4A8_QSERVE

        if use_w4a8_mxfp4_fp8:
            mode = mode | QuantMode.W4A8_MXFP4_FP8

        if use_w4a8_mxfp4_mxfp8:
            mode = mode | QuantMode.W4A8_MXFP4_MXFP8

        if use_w4a16_mxfp4:
            mode = mode | QuantMode.W4A16_MXFP4

        if use_mxfp8:
            mode = mode | QuantMode.MXFP8

        if use_nvfp4_plus:
            mode = mode | QuantMode.NVFP4_PLUS

        return mode

    @staticmethod
    def use_smooth_quant(per_token=False, per_channel=False):
        return QuantMode.from_description(True, True, per_token, per_channel)

    @staticmethod
    def use_qserve(per_group):
        return QuantMode.from_description(quantize_weights=True,
                                          quantize_activations=True,
                                          per_group=per_group,
                                          use_int4_weights=True,
                                          use_w4a8_qserve=True)

    @staticmethod
    def use_weight_only(use_int4_weights=False, per_group=False):
        return QuantMode.from_description(quantize_weights=True,
                                          quantize_activations=False,
                                          per_token=False,
                                          per_channel=False,
                                          per_group=per_group,
                                          use_int4_weights=use_int4_weights)

    @staticmethod
    def from_quant_algo(
        quant_algo: Optional[QuantAlgo] = None,
        kv_cache_quant_algo: Optional[QuantAlgo] = None,
    ) -> "QuantMode":
        assert quant_algo is None or quant_algo in QUANT_ALGO_LIST
        assert kv_cache_quant_algo is None or kv_cache_quant_algo in KV_CACHE_QUANT_ALGO_LIST
        if quant_algo == QuantAlgo.W8A16:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=False)
        elif quant_algo == QuantAlgo.W4A16:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True)
        elif quant_algo == QuantAlgo.W4A16_AWQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True,
                                                   per_group=True)
        elif quant_algo == QuantAlgo.W4A8_AWQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True,
                                                   per_group=True)
        elif quant_algo == QuantAlgo.W4A16_GPTQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True,
                                                   per_group=True)
        elif quant_algo == QuantAlgo.W8A16_GPTQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=False,
                                                   per_group=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL:
            quant_mode = QuantMode.use_smooth_quant(per_token=False,
                                                    per_channel=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_TENSOR_PLUGIN:
            quant_mode = QuantMode.use_smooth_quant(per_token=False,
                                                    per_channel=False)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN_PLUGIN:
            quant_mode = QuantMode.use_smooth_quant(per_token=True,
                                                    per_channel=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TENSOR_PLUGIN:
            quant_mode = QuantMode.use_smooth_quant(per_token=False,
                                                    per_channel=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_TENSOR_PER_TOKEN_PLUGIN:
            quant_mode = QuantMode.use_smooth_quant(per_token=True,
                                                    per_channel=False)
        elif quant_algo == QuantAlgo.W4A8_QSERVE_PER_GROUP:
            quant_mode = QuantMode.use_qserve(per_group=True)
        elif quant_algo == QuantAlgo.W4A8_QSERVE_PER_CHANNEL:
            quant_mode = QuantMode.use_qserve(per_group=False)
        elif quant_algo == QuantAlgo.FP8:
            quant_mode = QuantMode.from_description(use_fp8_qdq=True)
        elif quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN:
            quant_mode = QuantMode.from_description(use_fp8_rowwise=True)
        elif quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
            quant_mode = QuantMode.from_description(use_fp8_block_scales=True)
        elif quant_algo == QuantAlgo.NVFP4:
            quant_mode = QuantMode.from_description(use_nvfp4=True)
        elif quant_algo == QuantAlgo.NVFP4_AWQ:
            # NVFP4_AWQ uses the same QuantMode as NVFP4, distinction is at QuantAlgo level
            quant_mode = QuantMode.from_description(use_nvfp4=True)
        elif quant_algo == QuantAlgo.NVFP4_ARC:
            # NVFP4_ARC uses the same QuantMode as NVFP4, distinction is at QuantAlgo level
            quant_mode = QuantMode.from_description(use_nvfp4=True)
        elif quant_algo == QuantAlgo.W4A8_NVFP4_FP8:
            quant_mode = QuantMode.from_description(use_w4a8_nvfp4_fp8=True)
        elif quant_algo == QuantAlgo.W4A8_MXFP4_FP8:
            quant_mode = QuantMode.from_description(use_w4a8_mxfp4_fp8=True)
        elif quant_algo == QuantAlgo.W4A8_MXFP4_MXFP8:
            quant_mode = QuantMode.from_description(use_w4a8_mxfp4_mxfp8=True)
        elif quant_algo == QuantAlgo.W4A16_MXFP4:
            quant_mode = QuantMode.from_description(use_w4a16_mxfp4=True)
        elif quant_algo == QuantAlgo.MXFP8:
            quant_mode = QuantMode.from_description(use_mxfp8=True)
        elif quant_algo == QuantAlgo.W4A16_NVFP4:
            quant_mode = QuantMode.from_description(use_nvfp4=True)
        elif quant_algo == QuantAlgo.NVFP4_PLUS:
            quant_mode = QuantMode.from_description(use_nvfp4_plus=True)
        else:
            quant_mode = QuantMode(0)

        if kv_cache_quant_algo == QuantAlgo.INT8:
            quant_mode = quant_mode.set_int8_kv_cache()
        elif kv_cache_quant_algo == QuantAlgo.FP8:
            quant_mode = quant_mode.set_fp8_kv_cache()
        elif kv_cache_quant_algo == QuantAlgo.NVFP4:
            quant_mode = quant_mode.set_fp4_kv_cache()

        return quant_mode

    def to_dict(self):
        return {
            'use_smooth_quant':
            self.has_act_and_weight_quant(),
            'per_channel':
            self.has_per_channel_scaling(),
            'per_token':
            self.has_per_token_dynamic_scaling(),
            'per_group':
            self.has_per_group_scaling(),
            'int8_kv_cache':
            self.has_int8_kv_cache(),
            'enable_fp8':
            self.has_fp8_qdq(),
            'enable_fp8_rowwise':
            self.has_fp8_rowwise(),
            'enable_fp8_block_scales':
            self.has_fp8_block_scales(),
            'enable_nvfp4':
            self.has_nvfp4(),
            'enable_w4a8_nvfp4_fp8':
            self.has_w4a8_nvfp4_fp8(),
            'enable_w4a8_mxfp4_fp8':
            self.has_w4a8_mxfp4_fp8(),
            'enable_w4a8_mxfp4_mxfp8':
            self.has_w4a8_mxfp4_mxfp8(),
            'enable_w4a16_mxfp4':
            self.has_w4a16_mxfp4(),
            'enable_mxfp8':
            self.has_mxfp8(),
            'enable_nvfp4_plus':
            self.has_nvfp4_plus(),
            'fp8_kv_cache':
            self.has_fp8_kv_cache(),
            'use_weight_only':
            self.is_weight_only(),
            'weight_only_precision':
            'int8' if self.is_int8_weight_only() else 'int4',
        }


_INT8_ACT_AND_WEIGHT_MASK = int(QuantMode.INT8_WEIGHTS | QuantMode.ACTIVATIONS)
_ACT_OR_WEIGHT_QUANT_MASK = int(QuantMode.WEIGHTS_AND_ACTIVATIONS)
_KV_CACHE_QUANT_MASK = int(QuantMode.INT8_KV_CACHE | QuantMode.FP8_KV_CACHE
                           | QuantMode.NVFP4_KV_CACHE)
_MXFP4_MASK = int(QuantMode.W4A8_MXFP4_FP8 | QuantMode.W4A8_MXFP4_MXFP8
                  | QuantMode.W4A16_MXFP4)
_WEIGHT_QUANT_MASK = int(QuantMode.INT4_WEIGHTS | QuantMode.INT8_WEIGHTS)
_ANY_QUANT_NO_KV_MASK = int(QuantMode.INT4_WEIGHTS | QuantMode.INT8_WEIGHTS
                            | QuantMode.ACTIVATIONS | QuantMode.FP8_QDQ
                            | QuantMode.FP8_ROWWISE | QuantMode.W4A8_QSERVE
                            | QuantMode.FP8_1x128_128x128 | QuantMode.NVFP4
                            | QuantMode.W4A8_NVFP4_FP8
                            | QuantMode.W4A8_MXFP4_FP8 | QuantMode.W4A16_MXFP4
                            | QuantMode.W4A8_MXFP4_MXFP8 | QuantMode.MXFP8
                            | QuantMode.NVFP4_PLUS)
_ANY_QUANT_MASK = _ANY_QUANT_NO_KV_MASK | _KV_CACHE_QUANT_MASK


class GroupwiseQuantAlgo:
    BIAS = 1
    ZERO = 2
    PRE_QUANT_SCALE = 4
    W4A8_ALPHA = 8
    INT8_WEIGHT = 16


#: The Blackwell SM100 family, matching ``_utils.is_sm_100f``. The TRTLLM-Gen
#: cubin drop is sm_100f (family-compatible) plus arch-specific sm_100a /
#: sm_103a builds, so a family member without its own arch build -- SM107
#: (Rubin), say -- still runs the family kernel. Enumerating only the
#: architectures that happen to have their own build would reject the rest.
SM100_FAMILY_SM_VERSIONS: Tuple[int, ...] = tuple(range(100, 110))

#: SM architectures the dense FP4 GEMMs behind ``Linear`` ship kernels for,
#: keyed by :class:`QuantAlgo`. Where an algorithm has several dense backends
#: this is the union of what they accept, because any one of them running is
#: enough for the layer to build. MoE coverage is wider for some algorithms
#: and does not count: an architecture listed here has to run the dense GEMM.
#: An algorithm that is absent has no architecture restriction to fail fast
#: on.
#:
#: ``W4A16_NVFP4`` is deliberately absent: its weights are dequantized to the
#: activation dtype before the GEMM, so what finally runs is the
#: high-precision kernel, which every supported architecture has.
FP4_SUPPORTED_SM_VERSIONS: Dict[str, Tuple[int, ...]] = {
    QuantAlgo.NVFP4:
    SM100_FAMILY_SM_VERSIONS + (120, 121),
    QuantAlgo.NVFP4_AWQ:
    SM100_FAMILY_SM_VERSIONS + (120, 121),
    QuantAlgo.NVFP4_ARC:
    SM100_FAMILY_SM_VERSIONS + (120, 121),
    # TRTLLM-Gen alone, whose NVFP4 x FP8 cubins are arch-specific sm_100a /
    # sm_103a builds with no sm_100f one for the rest of the family to run.
    QuantAlgo.W4A8_NVFP4_FP8: (100, 103),
    QuantAlgo.W4A8_MXFP4_FP8:
    SM100_FAMILY_SM_VERSIONS,
    # The Cutlass MXFP8 x MXFP4 GEMM dispatches on the SM100 family only.
    QuantAlgo.W4A8_MXFP4_MXFP8:
    SM100_FAMILY_SM_VERSIONS,
    # Hopper through Cutlass and Triton, the SM100 family through TRTLLM-Gen.
    QuantAlgo.W4A16_MXFP4: (90, ) + SM100_FAMILY_SM_VERSIONS,
}

#: Architectures the Marlin weight-only NVFP4 kernels reach, on top of the
#: table above. Marlin dequantizes NVFP4 weights inside the GEMM, so it serves
#: an NVFP4 checkpoint on Ada and Hopper -- but a caller opts into it, hence
#: the ``marlin_available`` argument rather than a second unconditional entry.
NVFP4_MARLIN_SM_VERSIONS: Tuple[int, ...] = tuple(range(89, 100))

#: Algorithms whose weights the Marlin kernels can consume. ``NVFP4_ARC`` is
#: absent because ``Linear.get_quant_method`` only swaps the exact
#: ``NVFP4LinearMethod`` for the Marlin one, never its ARC subclass.
_MARLIN_CAPABLE_QUANT_ALGOS: FrozenSet[str] = frozenset({
    QuantAlgo.NVFP4,
    QuantAlgo.NVFP4_AWQ,
})


def _format_sm_versions(sm_versions: Optional[Iterable[int]]) -> str:
    """Name architectures for an error message, collapsing contiguous runs.

    ``(100, 103, 120, 121)`` reads as ``"SM100, SM103, SM120, SM121"``, while
    the eleven Marlin architectures collapse to ``"SM89-SM99"`` rather than
    filling the message. A pair is spelled out; only three or more collapse,
    since ``"SM120-SM121"`` is no shorter than naming both.
    """
    versions = sorted(set(sm_versions or ()))
    if not versions:
        return "no architecture"

    runs = []
    first = last = versions[0]
    for version in versions[1:]:
        if version == last + 1:
            last = version
            continue
        runs.append((first, last))
        first = last = version
    runs.append((first, last))

    parts = []
    for low, high in runs:
        if high - low >= 2:
            parts.append(f"SM{low}-SM{high}")
        else:
            parts.extend(f"SM{version}" for version in range(low, high + 1))
    return ", ".join(parts)


def get_fp4_supported_sm_versions(
        quant_algo: Optional[str],
        marlin_available: bool = False) -> Optional[Tuple[int, ...]]:
    """The SM architectures ``quant_algo`` runs on, or None when unrestricted.

    ``marlin_available`` says the caller can reach the Marlin weight-only
    kernels: the NVFP4 GEMM was given ``marlin`` among its allowed backends, or
    the layer resolved to ``MarlinNVFP4LinearMethod``. Without it an NVFP4
    checkpoint needs the FP4 tensor cores, and Ada/Hopper are out of range.
    """
    supported = FP4_SUPPORTED_SM_VERSIONS.get(quant_algo)
    if supported is None:
        return None
    if marlin_available and quant_algo in _MARLIN_CAPABLE_QUANT_ALGOS:
        return tuple(sorted(set(supported) | set(NVFP4_MARLIN_SM_VERSIONS)))
    return supported


def is_fp4_supported(sm: Optional[int],
                     quant_algo: Optional[str],
                     marlin_available: bool = False) -> bool:
    """Whether GPU architecture ``sm`` can run ``quant_algo``.

    An unknown architecture -- ``None``, or the ``-1`` that ``get_sm_version``
    reports with no visible device -- is accepted: there is nothing to fail
    fast on, and the kernel still refuses at launch.
    """
    if sm is None or sm < 0:
        return True
    supported = get_fp4_supported_sm_versions(quant_algo, marlin_available)
    return supported is None or sm in supported


def get_fp4_support_error_message(sm: Optional[int],
                                  quant_algo: Optional[str],
                                  marlin_available: bool = False,
                                  marlin_requested: bool = False) -> str:
    """Why ``sm`` cannot run ``quant_algo``, naming what can run it instead.

    ``marlin_requested`` says ``marlin`` is already among the allowed backends.
    When Marlin is still unavailable, the message then names what the Marlin
    kernels need instead of asking the caller to add it.
    """
    sm_str = f"SM{sm}" if sm is not None and sm >= 0 else "unknown GPU"
    supported = get_fp4_supported_sm_versions(quant_algo, marlin_available)
    message = (f"{quant_algo} is not supported on {sm_str}. Supported "
               f"architectures: {_format_sm_versions(supported)}.")
    if not marlin_available and quant_algo in _MARLIN_CAPABLE_QUANT_ALGOS:
        marlin_sm_versions = _format_sm_versions(NVFP4_MARLIN_SM_VERSIONS)
        if marlin_requested:
            message += (
                " 'marlin' is already in nvfp4_gemm_config.allowed_backends, "
                "but the weight-only Marlin kernels cannot serve this layer: "
                f"they need {marlin_sm_versions}, bfloat16 activations, no "
                "fused GEMM-allreduce, and a build that includes the Marlin "
                "ops.")
        else:
            message += (
                f" {marlin_sm_versions} can run it through the weight-only "
                "Marlin kernels instead; add 'marlin' to "
                "nvfp4_gemm_config.allowed_backends to enable them.")
    return message
