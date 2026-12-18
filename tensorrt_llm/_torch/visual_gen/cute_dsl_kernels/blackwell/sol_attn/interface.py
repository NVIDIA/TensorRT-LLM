"""Public Sol-Attn interface."""

from __future__ import annotations

import functools
import math

import torch

BLOCK_SIZE = 64
# The SM100 kernel serves both datacenter Blackwell steppings: the CuTe DSL JIT
# targets the device it compiles on and the kernel body uses no SM100-exclusive
# construct (measured identical on B200 and B300). RTX Blackwell (SM120) has no
# tcgen05/TMEM and uses its own warp-MMA kernel.
_CUTE_BACKENDS = {
    (10, 0): "cute_sm100",  # B200 / GB200
    (10, 3): "cute_sm100",  # B300 / GB300
    (12, 0): "cute_sm120",  # RTX Blackwell
}
_compiled = {}


def _validate_inputs(
    q,
    k,
    v,
    thresh_type,
    sink_tokens=0,
    sink_start=None,
):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must share shape [B, T, H, 128]")
    if q.shape[1] == 0 or q.shape[3] != 128:
        raise ValueError("Sol-Attn requires T > 0 and head dimension 128")
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise TypeError("q, k, and v must use torch.bfloat16")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, and v must be contiguous BTHD tensors")
    if thresh_type not in ("diag", "exact"):
        raise ValueError("thresh_type must be 'diag' or 'exact'")
    if not isinstance(sink_tokens, int):
        raise TypeError("sink_tokens must be an integer")
    if not 0 <= sink_tokens <= q.shape[1]:
        raise ValueError("sink_tokens must be in [0, T]")
    if sink_start is not None:
        if not isinstance(sink_start, int):
            raise TypeError("sink_start must be an integer or None")
        if not 0 <= sink_start <= q.shape[1]:
            raise ValueError("sink_start must be in [0, T]")
        if sink_start + sink_tokens > q.shape[1]:
            raise ValueError("sink_start + sink_tokens must be <= T")

    return tuple(torch.cuda.get_device_capability(q.device))


@functools.lru_cache(maxsize=1)
def _cute_runtime_available() -> bool:
    """Whether the optional CuTe DSL runtime can be imported."""

    try:
        import cuda.bindings.driver  # noqa: F401
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


def _backend_for_arch(
    arch: tuple[int, int],
    *,
    cute_available: bool | None = None,
) -> str:
    """Select the CuTe kernel for ``arch``, or raise if there is none.

    TensorRT-LLM raises instead of falling back to the Triton reference so a
    missing kernel is visible; the caller decides what to do about it.
    """

    cute_backend = _CUTE_BACKENDS.get(arch)
    if cute_backend is None:
        raise RuntimeError(
            f"Sol-Attn has no kernel for SM{arch[0]}{arch[1]}; supported "
            f"architectures are "
            f"{', '.join(f'SM{a}{b}' for a, b in sorted(_CUTE_BACKENDS))}."
        )
    available = (
        _cute_runtime_available()
        if cute_available is None
        else cute_available
    )
    if not available:
        raise RuntimeError(
            "Sol-Attn requires the CuTe DSL runtime (cutlass.cute and "
            "cuda.bindings.driver); neither could be imported."
        )
    return cute_backend


def get_sol_attn_backend(device: torch.device | str | int | None = None) -> str:
    """Return the backend selected for ``device`` without compiling it."""

    if device is None:
        device = torch.cuda.current_device()
    return _backend_for_arch(tuple(torch.cuda.get_device_capability(device)))


def _validate_cute(arch, tokens, kv_splits):
    if kv_splits != 1:
        raise ValueError(
            "kv_splits=2/4 was an SM90-only path; the shipped Blackwell "
            "kernels require kv_splits=1."
        )
    route_groups = ((tokens + 63) // 64 + 63) // 64
    if kv_splits > route_groups:
        raise ValueError("each KV split must contain at least one N64 route group")


# Preprocessing builds Triton TensorDescriptors straight from Q/K/V, and those
# require a 16-byte aligned base address and leading strides that are multiples
# of 16 bytes. A contiguous tensor can still break either: a view that starts
# mid-allocation, such as ``base[1:]`` in BF16, or a size-1 dimension carrying
# an arbitrary stride, which contiguity ignores. Copy just those tensors into
# canonical storage; compatible inputs are not touched.
_DESCRIPTOR_ALIGNMENT_BYTES = 16


def _aligned(x):
    align = _DESCRIPTOR_ALIGNMENT_BYTES
    if x.data_ptr() % align == 0 and all(
        stride * x.element_size() % align == 0 for stride in x.stride()[:-1]
    ):
        return x
    return x.clone(memory_format=torch.contiguous_format)


def _stream(device):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def _to_cute_tensors(tensors):
    from .common import to_cute_tensor

    return [to_cute_tensor(x) for x in tensors]


def _sink_block_range(tokens, sink_start, sink_tokens):
    blocks = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    if not sink_tokens:
        return blocks, blocks
    start = tokens - sink_tokens if sink_start is None else sink_start
    return (
        start // BLOCK_SIZE,
        (start + sink_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,
    )


def _compile_sm100(
    key,
    tensors,
    scale,
    sink_start_block,
    sink_end_block,
    stream,
):
    import cutlass.cute as cute

    from .sm100 import forward

    args = _to_cute_tensors(tensors)
    compiled = cute.compile(
        forward,
        *args,
        scale,
        sink_start_block,
        sink_end_block,
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled[key] = compiled
    return compiled, args


def _compile_sm120(
    key,
    tensors,
    scale,
    sink_start_block,
    sink_end_block,
    stream,
):
    import cutlass.cute as cute

    from .sm120 import make_kernel

    operator = make_kernel()
    args = _to_cute_tensors(tensors)
    compiled = cute.compile(
        operator,
        *args,
        scale,
        sink_start_block,
        sink_end_block,
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled[key] = compiled
    return compiled, args


# Compiler per kernel name in _CUTE_BACKENDS, so a new architecture mapped to
# an existing kernel name compiles that kernel rather than a default.
_COMPILERS = {
    "cute_sm100": _compile_sm100,
    "cute_sm120": _compile_sm120,
}


def _sol_attn_cute(
    q,
    k,
    v,
    *,
    arch,
    scale,
    tau,
    thresh_type,
    kv_splits,
    sink_tokens,
    sink_start,
):
    from .preprocess import prepare

    batch, tokens, heads, _ = q.shape

    with torch.cuda.device(q.device):
        kc, vc, threshold = prepare(
            q,
            k,
            v,
            scale=scale,
            tau=tau,
            thresh_type=thresh_type,
        )
        output = torch.empty_like(v)
        lse = torch.empty(
            (batch, tokens, heads),
            device=q.device,
            dtype=torch.float32,
        )
        stream = _stream(q.device)
        key = (q.device.index, arch, batch, tokens, heads, kv_splits)

        if arch not in _CUTE_BACKENDS:
            # Unreachable via sol_attn(): _backend_for_arch raises first. Kept
            # explicit so a missed guard cannot return the uninitialised
            # `output` buffer. Keyed off _CUTE_BACKENDS, not a literal.
            raise ValueError(f"no Sol-Attn CuTe kernel for SM{arch[0]}{arch[1]}")
        sink_start_block, sink_end_block = _sink_block_range(
            tokens,
            sink_start,
            sink_tokens,
        )
        tensors = [q, k, v, output, kc, vc, threshold, lse]
        compiled = _compiled.get(key)
        if compiled is None:
            compile_kernel = _COMPILERS[_CUTE_BACKENDS[arch]]
            compiled, args = compile_kernel(
                key,
                tensors,
                scale,
                sink_start_block,
                sink_end_block,
                stream,
            )
        else:
            args = _to_cute_tensors(tensors)
        compiled(
            *args,
            scale,
            sink_start_block,
            sink_end_block,
            stream=stream,
        )
    return output


def sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    tau: float = 1.0,
    thresh_type: str = "diag",
    kv_splits: int = 1,
    sink_tokens: int = 0,
    sink_start: int | None = None,
) -> torch.Tensor:
    """Compute noncausal Sol-Attn for contiguous BF16 BTHD tensors.

    ``sink_start`` and ``sink_tokens`` keep every KV block overlapping the
    corresponding contiguous token range exact for all queries. Omitting
    ``sink_start`` places the range at the token suffix.
    """

    arch = _validate_inputs(
        q,
        k,
        v,
        thresh_type,
        sink_tokens,
        sink_start,
    )
    if kv_splits != 1:
        raise ValueError(
            "kv_splits must be 1; the 2/4 path was SM90-only and this build "
            "ships Blackwell kernels with one split only."
        )
    _backend_for_arch(arch)  # raises on an architecture with no kernel
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if not (math.isfinite(scale) and scale > 0.0):
        # The online softmax tracks row maxima on unscaled scores, which is
        # only valid for a positive scale: zero gives NaN and a negative scale
        # turns masked logits into +inf.
        raise ValueError(f"scale must be finite and positive, got {scale}")
    tau = float(tau)

    _validate_cute(arch, q.shape[1], kv_splits)
    q, k, v = (_aligned(x) for x in (q, k, v))
    return _sol_attn_cute(
        q,
        k,
        v,
        arch=arch,
        scale=scale,
        tau=tau,
        thresh_type=thresh_type,
        kv_splits=kv_splits,
        sink_tokens=sink_tokens,
        sink_start=sink_start,
    )


__all__ = ["get_sol_attn_backend", "sol_attn"]
