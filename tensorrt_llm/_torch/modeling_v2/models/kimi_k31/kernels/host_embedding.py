# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 token lookup from a CUDA-mapped Grace host table."""

import torch
import triton
import triton.language as tl
from cuda.bindings import runtime as cudart
from torch import nn

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._utils import CUASSERT, prefer_pinned


@triton.jit
def _gather(table, ids, output, WIDTH: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row).to(tl.int64)
    token = tl.inline_asm_elementwise(
        "{ .reg .pred bad; setp.ge.u64 bad, $1, $2; @bad trap; mov.b64 $0, $1; }",
        "=l,l,l",
        [token, tl.full((), VOCAB, tl.int64)],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source = table.to(tl.pointer_type(tl.uint16))
    destination = output.to(tl.pointer_type(tl.uint16))
    values = tl.load(source + token * WIDTH + cols, mask=cols < WIDTH, other=0)
    tl.store(destination + row.to(tl.int64) * WIDTH + cols, values, mask=cols < WIDTH)


class HostEmbedding(nn.Embedding):
    """Keep the checkpoint's BF16 table in mapped host storage, including during loading."""

    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__(0, hidden, dtype=torch.bfloat16)
        self.num_embeddings = vocab
        self._host_weight = None

    def load(self, source: torch.Tensor) -> None:
        if (
            source.shape != (self.num_embeddings, self.embedding_dim)
            or source.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"Expected BF16 embedding {(self.num_embeddings, self.embedding_dim)}, "
                f"got {source.shape} {source.dtype}"
            )
        if self._host_weight is None:
            device = self.weight.device
            host = torch.empty(
                source.shape, device="cpu", dtype=source.dtype, pin_memory=prefer_pinned()
            )
            if not host.is_pinned():
                raise RuntimeError("Kimi host embeddings require CUDA-mapped host memory")
            (pointer,) = CUASSERT(cudart.cudaHostGetDevicePointer(host.data_ptr(), 0))
            view = pack_strided_memory(
                int(pointer), host.nbytes, host.nbytes, 1, torch.uint8, device.index
            )
            self.weight.data = view.view(torch.bfloat16).view_as(host)
            self._host_weight = host
        self._host_weight.copy_(source)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.dtype not in (torch.int32, torch.int64) or input.device != self.weight.device:
            return super().forward(input)
        ids = input.contiguous().view(-1)
        output = self.weight.new_empty((*input.shape, self.embedding_dim))
        if ids.numel():
            block = 512
            _gather[(ids.numel(), triton.cdiv(self.embedding_dim, block))](
                self.weight, ids, output, self.embedding_dim, self.num_embeddings, block
            )
        return output
