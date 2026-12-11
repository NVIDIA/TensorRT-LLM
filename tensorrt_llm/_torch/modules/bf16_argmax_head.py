# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

_HIDDEN_SIZE = 5120
# At M=16 the stock replicated BF16 epilogue is already faster on GB300.
_MAX_ROWS = 12
_MIN_VOCAB = 8192
_VOCAB_LIMIT = 1 << 18


_prepared: dict[torch.device, bool] = {}


def _is_operand(tensor: torch.Tensor) -> bool:
    return (
        tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 2
        and tensor.shape[1] == _HIDDEN_SIZE
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
    )


def prepare_bf16_head(weight: torch.Tensor) -> bool:
    """Prime the native kernel for the unquantized [vocab, 5120] checkpoint weight."""
    if not _is_operand(weight):
        return False
    device = weight.device
    if device not in _prepared:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return False
            _prepared[device] = torch.ops.trtllm.prepare_bf16_head_sm103(device.index)
    return _prepared[device]


def configure_bf16_head(head: torch.nn.Module) -> None:
    """Select the SM103 path after a DeepSeek-V4.1 shell loads or shares its weights."""
    from .embedding import LMHead

    if isinstance(head, LMHead):
        head.use_sm103_bf16_head = (
            getattr(head, "weight", None) is not None
            and not head.has_any_quant
            and head.lora is None
            and head.bias is None
            and head.output_dtype in (None, torch.bfloat16)
            and prepare_bf16_head(head.weight)
        )


def _supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling()
        and _is_operand(x)
        and 0 < x.shape[0] <= _MAX_ROWS
        and x.device == weight.device
        and prepare_bf16_head(weight)
    )


def try_bf16_head_keys(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    valid_vocab: int,
    keys: torch.Tensor,
    vocab_offset: int = 0,
) -> torch.Tensor | None:
    """Fold rounded logits into ordered int64 keys, with the lowest global token winning ties."""
    if not _supports(x, weight) or not _MIN_VOCAB <= valid_vocab <= weight.shape[0]:
        return None
    rows = x.shape[0]
    if not 0 <= vocab_offset < _VOCAB_LIMIT - valid_vocab:
        return None
    torch.ops.trtllm.bf16_head_sm103(x, weight, valid_vocab, vocab_offset, keys)
    return keys[:rows]


def try_bf16_head_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Materialize the short TP8 verification projection, including aligned thirds of a shard."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or x.ndim != 2
        or not 1 <= x.shape[0] <= 6
        or weight.ndim != 2
        or weight.shape[0] not in (5376, 5408, 16160)
        or not _supports(x, weight)
        # Changing the reference backend, tuning policy or workspace can
        # change the split-K reduction order even with FP32 accumulation.
        or torch.__version__ != "2.15.0+cu132"
        or torch.cuda.tunable.is_enabled()
        or torch.backends.cuda.preferred_blas_library().name != "Cublas"
        or torch.backends.cuda.cublas_workspace_size() != 32 * 1024 * 1024
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
        or torch.are_deterministic_algorithms_enabled()
        or x.data_ptr() % 256 != 0
        or weight.data_ptr() % 256 != 0
    ):
        return None
    return torch.ops.trtllm.bf16_head_logits_sm103(x, weight)
