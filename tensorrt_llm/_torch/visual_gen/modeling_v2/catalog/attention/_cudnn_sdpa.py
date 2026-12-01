# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense cuDNN and trtllm-gen FP8 attention for BSHD tensors."""

import math
import threading
from functools import lru_cache
from typing import Any

import cudnn
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm.logger import logger

from ..quantization.fp8_quantize import quantize_e4m3_per_tensor

_handle_lock = threading.Lock()

_FP8_DENSE_FMHA_VARIANTS: dict[str, bool | None] = {
    "cudnn": None,
    "trtllm-gen": False,
    "trtllm-gen-fp16sm": True,
}
_FMHA_LOG2E = math.log2(math.e)
_fmha_state: dict[str, Any] = {}


def _device_sm_version(device: torch.device) -> int:
    """SM version (e.g. 107) of ``device``, not of CUDA device 0."""
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _fmha_load(device: torch.device) -> dict[str, Any]:
    """Check ``trtllm::fmha_dense_fp8`` once per process and cache per-device constants."""
    if "checked" not in _fmha_state:
        if not hasattr(torch.ops.trtllm, "fmha_dense_fp8_is_supported"):
            raise RuntimeError(
                "fp8_dense_fmha: trtllm::fmha_dense_fp8 is not registered in this build of TensorRT-LLM"
            )
        _fmha_state["checked"] = True
    key = str(device)
    if key not in _fmha_state:
        _fmha_state[key] = {
            # scale_bmm1 = [1 / log2 e, dq * dk * sm_scale * log2 e] = base + weight * (dq * dk)
            "base": torch.tensor([1.0 / _FMHA_LOG2E, 0.0], dtype=torch.float32, device=device),
            "weight": {},
            "cu": {},
            "supported": {},
            "fold_checked": False,
        }
    return _fmha_state[key]


def _contiguous_fp8(x: torch.Tensor) -> torch.Tensor:
    """Contiguous copy of a float8 view whose last dimension is dense."""
    if x.is_contiguous():
        return x
    if x.dtype == torch.float8_e4m3fn and x.stride(-1) == 1 and x.shape[-1] % 4 == 0:
        return x.view(torch.int32).contiguous().view(torch.float8_e4m3fn)
    return x.contiguous()


def _fmha_tokens_view(x: torch.Tensor, t: int, h: int, d: int, strided: bool) -> torch.Tensor:
    """``[T, H, D]`` view of ``x`` for ``fmha_dense_fp8``: in-place strided when valid, else packed."""
    if (
        strided
        and not x.is_contiguous()
        and x.dim() == 4
        and x.shape[0] == 1
        and x.stride(-1) == 1
        and x.stride(-2) == d
        and (x.stride(1) * x.element_size()) % 16 == 0
        and x.data_ptr() % 16 == 0
    ):
        return x[0]
    return _contiguous_fp8(x).view(t, h, d)


@torch.compiler.disable
def fmha_dense_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fp8_descales: torch.Tensor,
    sm_scale: float,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
    *,
    variant: str,
    skip_corr_threshold: float = 0.0,
    strided: bool = False,
) -> torch.Tensor:
    """Dense non-causal self-attention on pre-quantized E4M3 Q/K/V ``[B, S, H, D]`` via ``trtllm::fmha_dense_fp8``."""
    fp16_softmax = _FP8_DENSE_FMHA_VARIANTS[variant]
    b, s, h, d = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "fp8_dense_fmha: trtllm-gen dense FP8 FMHA needs q, k and v of one [B, S, H, D] shape."
        )
    st = _fmha_load(q.device)
    if (h, d, s) not in st["supported"]:
        ok = bool(torch.ops.trtllm.fmha_dense_fp8_is_supported(d, h, out_dtype, fp16_softmax))
        info = ("supported" if ok else "unsupported") + f" (fp16_softmax={fp16_softmax})"
        logger.info(
            f"[cudnn sdpa] fp8_dense_fmha={variant} H={h} D={d} S={s} out={out_dtype}: {info}"
        )
        st["supported"][(h, d, s)] = ok
        if not ok:
            raise RuntimeError(f"fp8_dense_fmha={variant}: {info}")
    cu_seqlens = st["cu"].get((b, s))
    if cu_seqlens is None:
        cu_seqlens = st["cu"][(b, s)] = torch.arange(b + 1, dtype=torch.int32, device=q.device) * s
    t = b * s
    q8, k8, v8 = (_fmha_tokens_view(x, t, h, d, strided) for x in (q, k, v))
    descales = fp8_descales.to(torch.float32).reshape(3)
    if fp16_softmax:
        if not st["fold_checked"]:
            prod = float((descales[0] * descales[1]).item()) * sm_scale * _FMHA_LOG2E
            if abs(prod - 1.0) > 1e-4:
                raise RuntimeError(
                    f"fp8_dense_fmha={variant}: dq * dk * sm_scale * log2e = {prod:.6f} != 1; "
                    "the producer must fold the softmax scale into the Q / K FP8 scales."
                )
            logger.info(f"[cudnn sdpa] fold check passed: dq * dk * sm_scale * log2e = {prod:.7f}")
            st["fold_checked"] = True
        scale_bmm1 = None
    else:
        weight = st["weight"].get(sm_scale)
        if weight is None:
            weight = st["weight"][sm_scale] = torch.tensor(
                [0.0, sm_scale * _FMHA_LOG2E], dtype=torch.float32, device=q.device
            )
        scale_bmm1 = torch.addcmul(st["base"], weight, (descales[0:1] * descales[1:2]).expand(2))
    o = torch.ops.trtllm.fmha_dense_fp8(
        q8,
        k8,
        v8,
        cu_seqlens,
        s,
        scale_bmm1,
        descales[2:3].contiguous(),
        fp16_softmax,
        out_dtype,
        skip_corr_threshold,
    )
    o = o.view(b, s, h, d)
    if out is not None:
        out.copy_(o)
        return out
    return o


@lru_cache(maxsize=None)
def _device_handle(device: torch.device):
    with torch.cuda.device(device):
        return cudnn.create_handle()


@lru_cache(maxsize=1)
def _library_version() -> int:
    version = cudnn.backend_version()
    torch_version = torch.backends.cudnn.version()
    if version != torch_version:
        logger.critical(
            f"PyTorch cuDNN version {torch_version} differs from frontend version {version}."
        )
    return version


def _round_up(size: int, multiple: int) -> int:
    return (size + multiple - 1) // multiple * multiple


def _quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data, descale = quantize_e4m3_per_tensor(x.contiguous())
    return data.transpose(1, 2), descale.float().reshape(1, 1, 1, 1)


def _quantize_mxfp8_qk(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block Q/K along the head dimension with scale tiles aligned per head."""
    b, h, s, d = x.shape
    padded_s = _round_up(s, 128)
    if s != padded_s:
        padded = x.new_zeros(b, h, padded_s, d)
        padded[:, :, :s] = x
    else:
        padded = x.contiguous()
    data, factors = mxfp8_quantize(padded.reshape(-1, d), True, 32)
    return data.view(b, h, padded_s, d)[:, :, :s], factors.view(
        b, h, padded_s, _round_up(d // 32, 4)
    )


def _quantize_mxfp8_v(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block V along the sequence dimension contracted by the second matmul."""
    b, h, s, d = x.shape
    padded_s, padded_d = _round_up(s, 128), _round_up(d, 128)
    transposed = x.new_zeros(b, h, padded_d, padded_s)
    transposed[:, :, :d, :s] = x.transpose(2, 3)
    data, factors = mxfp8_quantize(transposed.reshape(-1, padded_s), True, 32)
    data = data.view(b, h, padded_d, padded_s)[:, :, :d, :s].transpose(2, 3).contiguous()
    factors = factors.view(b, h, padded_d, _round_up(padded_s // 32, 4)).transpose(2, 3)
    return data, factors


class CudnnSdpaRunner:
    """Build and execute dense cuDNN attention using model-owned plan and scale caches."""

    _padding_prefix_cache: tuple[torch.Tensor, int | None, list[int]] | None = None

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        qk_dtype: str | None,
        v_dtype: str | None,
        graphs: dict,
        scales: dict,
        sm_scale: float | None = None,
        fp8_dense_fmha: str = "cudnn",
        fp8_skip_corr_threshold: float = 0.0,
        fp8_strided_views: bool = False,
    ) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1 / math.sqrt(head_dim) if sm_scale is None else sm_scale
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("cuDNN SDPA requires a BF16 or FP16 output dtype.")
        self.dtype = dtype
        if qk_dtype != v_dtype or qk_dtype not in (None, "fp8", "mxfp8"):
            raise ValueError("cuDNN quantized SDPA requires matching FP8 or MXFP8 Q/K/V.")
        self.quant_dtype = qk_dtype
        if fp8_dense_fmha not in _FP8_DENSE_FMHA_VARIANTS:
            raise ValueError(
                f"fp8_dense_fmha={fp8_dense_fmha!r}: expected one of "
                f"{sorted(_FP8_DENSE_FMHA_VARIANTS)}"
            )
        if fp8_dense_fmha != "cudnn" and self.quant_dtype != "fp8":
            raise ValueError("fp8_dense_fmha needs the per-tensor 'fp8' quant_attention_config")
        if not 0.0 <= fp8_skip_corr_threshold <= 8.0:
            raise ValueError("fp8_skip_corr_threshold must be in [0, 8]")
        self.fp8_dense_fmha = fp8_dense_fmha
        self.fp8_skip_corr_threshold = float(fp8_skip_corr_threshold)
        self.fp8_strided_views = bool(fp8_strided_views)
        version = _library_version()
        if version < 90100 or (self.quant_dtype == "mxfp8" and version < 92100):
            raise RuntimeError("cuDNN SDPA requires cuDNN 9.1 or later, or 9.21 for MXFP8.")
        if self.quant_dtype and head_dim > 128:
            raise ValueError("Quantized cuDNN attention requires head_dim <= 128.")
        if self.quant_dtype == "mxfp8" and head_dim % 32:
            raise ValueError("cuDNN MXFP8 requires head_dim to be a multiple of 32.")
        self._graphs = graphs
        self._scales = scales

    @torch.compiler.disable
    def _softmax_scales(self, device: torch.device):
        with _handle_lock:
            if device not in self._scales:
                scale = torch.full((1, 1, 1, 1), 448.0, dtype=torch.float32, device=device)
                self._scales[device] = (scale, scale.reciprocal(), torch.ones_like(scale))
            return self._scales[device]

    def _build(self, buffers: dict[str, torch.Tensor], output: torch.Tensor):
        out_dtype = (
            cudnn.data_type.HALF if self.dtype == torch.float16 else cudnn.data_type.BFLOAT16
        )
        io_dtype = cudnn.data_type.FP8_E4M3 if self.quant_dtype else out_dtype
        f32 = cudnn.data_type.FLOAT
        graph = cudnn.pygraph(
            io_data_type=io_dtype,
            intermediate_data_type=f32,
            compute_data_type=f32,
            name=f"sdpa_{self.quant_dtype or 'dense'}",
        )
        inputs = {}
        for name, tensor in buffers.items():
            kwargs = {}
            if name in ("q", "k", "v"):
                data_type = io_dtype
            elif self.quant_dtype == "mxfp8":
                data_type = cudnn.data_type.FP8_E8M0
                kwargs["reordering_type"] = cudnn.tensor_reordering.F8_128x4
            else:
                data_type = f32
            inputs[name] = graph.tensor(
                name=name,
                dim=list(tensor.shape),
                stride=list(tensor.stride()),
                data_type=data_type,
                **kwargs,
            )
        sdpa_options = dict(attn_scale=self.scale, use_causal_mask=False, generate_stats=False)
        if self.quant_dtype is None:
            out, _ = graph.sdpa(**inputs, **sdpa_options)
            amax = ()
        elif self.quant_dtype == "fp8":
            out, _, amax_s, amax_o = graph.sdpa_fp8(**inputs, **sdpa_options)
            amax = (amax_s, amax_o)
        else:
            out, _, amax_o = graph.sdpa_mxfp8(**inputs, **sdpa_options)
            amax = (amax_o,)
        out.set_output(True).set_dim(list(output.shape)).set_stride(
            list(output.stride())
        ).set_data_type(out_dtype)
        amax = tuple(tensor for tensor in amax if tensor is not None)
        for tensor in amax:
            tensor.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(
                f32
            )
        graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        return graph, graph.get_workspace_size(), inputs, out, amax

    @torch.compiler.disable
    def _execute(self, buffers: dict[str, torch.Tensor], output: torch.Tensor) -> None:
        device = output.device
        key = (
            device,
            self.dtype,
            self.quant_dtype,
            self.scale,
            tuple((name, x.shape, x.stride()) for name, x in buffers.items()),
        )
        with torch.cuda.device(device), _handle_lock:
            if key not in self._graphs:
                if self.quant_dtype and _device_sm_version(device) not in (100, 103, 107):
                    raise RuntimeError(
                        "cuDNN quantized attention requires an NVIDIA Blackwell- or Rubin-class "
                        "GPU (SM 100, 103 or 107)."
                    )
                self._graphs[key] = self._build(buffers, output)
            graph, workspace_size, inputs, out, amax = self._graphs[key]
            bindings = {desc: buffers[name] for name, desc in inputs.items()}
            bindings[out] = output
            for desc in amax:
                bindings[desc] = torch.empty(1, 1, 1, 1, dtype=torch.float32, device=device)
            workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
            handle = _device_handle(device)
            cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream(device).cuda_stream)
            graph.execute(bindings, workspace, handle=handle)

    @classmethod
    def _padding_prefix_lengths(cls, key_padding_mask: torch.Tensor) -> list[int]:
        """Per-item valid-prefix lengths of a trailing-padding mask, read from host once."""
        version = None if torch.is_inference(key_padding_mask) else key_padding_mask._version
        with _handle_lock:
            cached = cls._padding_prefix_cache
            if (
                version is not None
                and cached is not None
                and cached[0] is key_padding_mask
                and cached[1] == version
            ):
                return cached[2]
        mask = key_padding_mask.cpu()
        lengths = mask.sum(dim=1).tolist()
        expected = torch.arange(mask.shape[1]).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
        if not torch.equal(mask, expected):
            raise ValueError("cuDNN padded self-attention requires trailing padding.")
        with _handle_lock:
            cls._padding_prefix_cache = (key_padding_mask, version, lengths)
        return lengths

    @torch.compiler.disable
    def _run_padded(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor,
        fp8_descales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each batch item over its valid prefix; padded output rows are zero."""
        if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != q.shape[:2]:
            raise ValueError("cuDNN padding mask must be boolean with shape [batch, sequence].")
        lengths = self._padding_prefix_lengths(key_padding_mask)
        seq_len = q.shape[1]
        output = q.new_empty((len(lengths), seq_len, self.num_heads, v.shape[3]), dtype=self.dtype)
        for batch_idx, length in enumerate(lengths):
            if length < seq_len:
                output[batch_idx, length:].zero_()
            if length:
                item = slice(batch_idx, batch_idx + 1)
                self._run_unpadded(
                    q[item, :length],
                    k[item, :length],
                    v[item, :length],
                    fp8_descales=fp8_descales,
                    out=output[item, :length],
                )
        return output

    def _run_unpadded(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        fp8_descales: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pre_quantized = q.dtype == torch.float8_e4m3fn
        if pre_quantized:
            if self.quant_dtype != "fp8" or fp8_descales is None or fp8_descales.numel() != 3:
                raise ValueError(
                    "FP8 q / k / v need the per-tensor 'fp8' recipe and fp8_descales of 3 values."
                )
            if k.dtype != q.dtype or v.dtype != q.dtype:
                raise ValueError("FP8 q, k and v must all be float8_e4m3fn.")
            if self.fp8_dense_fmha != "cudnn":
                return fmha_dense_fp8(
                    q,
                    k,
                    v,
                    fp8_descales,
                    self.scale,
                    self.dtype,
                    out,
                    variant=self.fp8_dense_fmha,
                    skip_corr_threshold=self.fp8_skip_corr_threshold,
                    strided=self.fp8_strided_views,
                )
        else:
            q, k, v = q.to(self.dtype), k.to(self.dtype), v.to(self.dtype)

        if self.quant_dtype is None:
            buffers = {
                name: x.contiguous().transpose(1, 2) for name, x in (("q", q), ("k", k), ("v", v))
            }
        else:
            if self.quant_dtype == "fp8":
                if pre_quantized:
                    q_q, k_q, v_q = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
                    descales = fp8_descales.to(torch.float32)
                    q_data, k_data, v_data = (
                        q_q.transpose(1, 2),
                        k_q.transpose(1, 2),
                        v_q.transpose(1, 2),
                    )
                    dq = descales[0:1].reshape(1, 1, 1, 1)
                    dk = descales[1:2].reshape(1, 1, 1, 1)
                    dv = descales[2:3].reshape(1, 1, 1, 1)
                else:
                    q_data, dq = _quantize_fp8(q)
                    k_data, dk = _quantize_fp8(k)
                    v_data, dv = _quantize_fp8(v)
            else:
                q_data, dq = _quantize_mxfp8_qk(q.transpose(1, 2))
                k_data, dk = _quantize_mxfp8_qk(k.transpose(1, 2))
                v_data, dv = _quantize_mxfp8_v(v.transpose(1, 2))
            buffers = dict(q=q_data, k=k_data, v=v_data, descale_q=dq, descale_k=dk, descale_v=dv)
            if self.quant_dtype == "fp8":
                scale_s, descale_s, scale_o = self._softmax_scales(q.device)
                buffers.update(descale_s=descale_s, scale_s=scale_s, scale_o=scale_o)
        if out is None:
            output = torch.empty(q.shape, dtype=self.dtype, device=q.device)
        else:
            b, s_q, h_q, d_v = q.shape
            if (
                out.shape != (b, s_q, h_q, d_v)
                or out.dtype != self.dtype
                or out.stride()[1:] != (h_q * d_v, d_v, 1)
                or (b > 1 and out.stride(0) != s_q * h_q * d_v)
            ):
                raise ValueError(
                    "cuDNN attention: `out` must be a packed NHD view of the problem shape."
                )
            output = out
        self._execute(buffers, output.transpose(1, 2))
        return output

    def run_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        discard_padded_queries: bool = False,
        fp8_descales: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2:] != (self.num_heads, self.head_dim)
        ):
            raise ValueError(
                "cuDNN attention requires matching [batch, rows, configured heads, head_dim] tensors."
            )
        if key_padding_mask is not None:
            if not discard_padded_queries:
                raise ValueError(
                    "cuDNN padding requires dense self-attention with discarded padded queries."
                )
            return self._run_padded(q, k, v, key_padding_mask, fp8_descales=fp8_descales)
        return self._run_unpadded(q, k, v, fp8_descales=fp8_descales, out=out)
