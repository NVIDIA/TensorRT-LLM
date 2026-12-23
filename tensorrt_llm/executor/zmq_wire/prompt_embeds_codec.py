# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PromptEmbeds and PromptEmbedsIdentity codec for trtllm.engine.v1 (v1.5+)."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from ...contracts.engine.v1 import bindings as pb
from ...inputs.prompt_embeds import (
    _ROW_DIGEST_LEN,
    PromptEmbeds,
    _all_finite,
    _identity_digest,
    _row_digests,
)

_UINT32_MAX = (1 << 32) - 1

_DTYPE_TO_PROTO: dict[torch.dtype, int] = {
    torch.float16: pb.common_pb2.DTYPE_F16,
    torch.bfloat16: pb.common_pb2.DTYPE_BF16,
    torch.float32: pb.common_pb2.DTYPE_F32,
}
_PROTO_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_PROTO.items()}


def _validate_positions(positions: object, *, prompt_len: Optional[int] = None) -> list[int]:
    if not isinstance(positions, torch.Tensor):
        raise TypeError(
            f"prompt_embeds.positions must be a torch.Tensor, got {type(positions).__name__}"
        )
    if positions.dim() != 1:
        raise ValueError(f"prompt_embeds.positions must be 1-D, got shape {tuple(positions.shape)}")
    if positions.dtype != torch.int64:
        raise TypeError(f"prompt_embeds.positions must be int64, got {positions.dtype}")
    if positions.device.type != "cpu":
        raise ValueError(f"prompt_embeds.positions must be on CPU, got {positions.device}")
    if not positions.is_contiguous():
        raise ValueError("prompt_embeds.positions must be contiguous")
    pos_list = positions.tolist()
    if not pos_list:
        raise ValueError("prompt_embeds.positions must be non-empty")
    prev = -1
    for p in pos_list:
        if p < 0 or p > _UINT32_MAX:
            raise ValueError(f"prompt_embeds position {p} out of uint32 range")
        if p <= prev:
            raise ValueError("prompt_embeds.positions must be strictly increasing")
        prev = p
    if prompt_len is not None and pos_list[-1] >= prompt_len:
        raise ValueError(
            f"prompt_embeds position {pos_list[-1]} out of bounds for prompt length {prompt_len}"
        )
    return pos_list


def _validate_identity_fields(
    pe: object, *, prompt_len: Optional[int] = None
) -> tuple[PromptEmbeds, list[int], int, bytes, bytes]:
    if not isinstance(pe, PromptEmbeds):
        raise TypeError(f"prompt_embeds must be a PromptEmbeds, got {type(pe).__name__}")
    proto_dtype = _DTYPE_TO_PROTO.get(pe.dtype)
    if proto_dtype is None:
        raise TypeError(f"Unsupported prompt_embeds dtype: {pe.dtype}")
    hidden_size = pe.hidden_size
    if (
        not isinstance(hidden_size, int)
        or isinstance(hidden_size, bool)
        or hidden_size <= 0
        or hidden_size > _UINT32_MAX
    ):
        raise ValueError(
            f"prompt_embeds.hidden_size must be in 1..{_UINT32_MAX}, got {hidden_size!r}"
        )
    pos_list = _validate_positions(pe.positions, prompt_len=prompt_len)
    row_digests = pe.row_digests
    expected_rd_len = len(pos_list) * _ROW_DIGEST_LEN
    if not isinstance(row_digests, bytes) or len(row_digests) != expected_rd_len:
        raise ValueError(
            f"prompt_embeds.row_digests must be {expected_rd_len} bytes, "
            f"got {type(row_digests).__name__} of length "
            f"{len(row_digests) if isinstance(row_digests, (bytes, bytearray)) else 'N/A'}"
        )
    digest = pe.digest
    if not isinstance(digest, str) or len(digest) != _ROW_DIGEST_LEN * 2:
        raise ValueError("prompt_embeds.digest must be a 64-character hex string")
    try:
        digest_bytes = bytes.fromhex(digest)
    except ValueError as exc:
        raise ValueError("prompt_embeds.digest must be valid hex") from exc
    if len(digest_bytes) != _ROW_DIGEST_LEN:
        raise ValueError("prompt_embeds.digest must decode to 32 bytes")
    return pe, pos_list, proto_dtype, row_digests, digest_bytes


def validate_native_prompt_embeds(
    pe: object, *, require_identity_only: bool = False, prompt_len: Optional[int] = None
) -> PromptEmbeds:
    """Validate a native PromptEmbeds instance at the ZMQ wire boundary."""
    validated, pos_list, _proto_dtype, _rd, _db = _validate_identity_fields(
        pe, prompt_len=prompt_len
    )
    if validated.embeds is None:
        if validated.prefillable:
            raise ValueError(
                "prompt_embeds with embeds=None and prefillable=True is not representable on wire"
            )
    else:
        if require_identity_only:
            raise ValueError("handoff prompt_embeds must be identity-only (embeds=None)")
        if not validated.prefillable:
            raise ValueError("prompt_embeds with embeds!=None and prefillable=False is invalid")
        embeds = validated.embeds
        if not isinstance(embeds, torch.Tensor):
            raise TypeError(
                f"prompt_embeds.embeds must be a torch.Tensor, got {type(embeds).__name__}"
            )
        if embeds.is_sparse or embeds.layout != torch.strided:
            raise TypeError("prompt_embeds.embeds must be a dense strided tensor")
        if embeds.device.type != "cpu":
            raise ValueError(f"prompt_embeds.embeds must be on CPU, got {embeds.device}")
        if embeds.dtype != validated.dtype:
            raise ValueError(
                f"prompt_embeds.embeds dtype {embeds.dtype} != identity dtype {validated.dtype}"
            )
        expected_shape = (len(pos_list), validated.hidden_size)
        if tuple(embeds.shape) != expected_shape:
            raise ValueError(
                f"prompt_embeds.embeds shape {tuple(embeds.shape)} != expected {expected_shape}"
            )
        if not embeds.is_contiguous():
            raise ValueError("prompt_embeds.embeds must be contiguous")
        if not _all_finite(embeds):
            raise ValueError("prompt_embeds.embeds contains non-finite values")
    return validated


def prompt_embeds_identity_equal(a: PromptEmbeds, b: PromptEmbeds) -> bool:
    """Compare two validated PromptEmbeds objects by identity metadata without tensor == traps."""
    if a is b:
        return True
    return (
        a.dtype == b.dtype
        and a.hidden_size == b.hidden_size
        and a.digest.lower() == b.digest.lower()
        and a.row_digests == b.row_digests
        and a.positions.shape == b.positions.shape
        and bool(torch.equal(a.positions, b.positions))
    )


def encode_prompt_embeds_identity(
    pe: object, *, prompt_len: Optional[int] = None
) -> pb.disagg_pb2.PromptEmbedsIdentity:
    """Encode PromptEmbeds metadata (no rows) into disagg_pb2.PromptEmbedsIdentity."""
    validated, pos_list, proto_dtype, row_digests, digest_bytes = _validate_identity_fields(
        pe, prompt_len=prompt_len
    )
    return pb.disagg_pb2.PromptEmbedsIdentity(
        positions=pos_list,
        hidden_size=validated.hidden_size,
        dtype=proto_dtype,
        row_digests=row_digests,
        digest=digest_bytes,
    )


def decode_prompt_embeds_identity(
    msg: pb.disagg_pb2.PromptEmbedsIdentity,
    *,
    prompt_len: Optional[int] = None,
) -> PromptEmbeds:
    """Decode and verify disagg_pb2.PromptEmbedsIdentity into an identity-only PromptEmbeds."""
    pos_list = list(msg.positions)
    if not pos_list:
        raise ValueError("PromptEmbedsIdentity.positions must be non-empty")
    prev = -1
    for p in pos_list:
        if p < 0 or p > _UINT32_MAX:
            raise ValueError(f"PromptEmbedsIdentity position {p} out of uint32 range")
        if p <= prev:
            raise ValueError("PromptEmbedsIdentity.positions must be strictly increasing")
        prev = p
    if prompt_len is not None and pos_list[-1] >= prompt_len:
        raise ValueError(
            f"PromptEmbedsIdentity position {pos_list[-1]} out of bounds for prompt length {prompt_len}"
        )
    hidden_size = int(msg.hidden_size)
    if hidden_size <= 0 or hidden_size > _UINT32_MAX:
        raise ValueError(f"PromptEmbedsIdentity.hidden_size must be positive, got {hidden_size}")
    dtype = _PROTO_TO_DTYPE.get(int(msg.dtype))
    if dtype is None:
        raise ValueError(f"PromptEmbedsIdentity.dtype {int(msg.dtype)} is unsupported")
    row_digests = bytes(msg.row_digests)
    expected_rd_len = len(pos_list) * _ROW_DIGEST_LEN
    if len(row_digests) != expected_rd_len:
        raise ValueError(
            f"PromptEmbedsIdentity.row_digests length {len(row_digests)} != expected {expected_rd_len}"
        )
    digest_bytes = bytes(msg.digest)
    if len(digest_bytes) != _ROW_DIGEST_LEN:
        raise ValueError(
            f"PromptEmbedsIdentity.digest length {len(digest_bytes)} != {_ROW_DIGEST_LEN}"
        )
    positions = torch.tensor(pos_list, dtype=torch.int64, device="cpu")
    expected_digest = _identity_digest(dtype, hidden_size, positions, row_digests)
    wire_digest = digest_bytes.hex()
    if wire_digest != expected_digest:
        raise ValueError("PromptEmbedsIdentity.digest does not match identity fields")
    return PromptEmbeds(
        embeds=None,
        positions=positions,
        hidden_size=hidden_size,
        dtype=dtype,
        row_digests=row_digests,
        digest=expected_digest,
        prefillable=False,
    )


def encode_prompt_embeds(
    pe: object,
    *,
    phase: int,
    prompt_len: int,
    encode_tensor: Callable[[object], pb.common_pb2.TensorRef],
) -> pb.request_pb2.PromptEmbeds:
    """Encode native PromptEmbeds into request_pb2.PromptEmbeds."""
    validated = validate_native_prompt_embeds(pe, prompt_len=prompt_len)
    if validated.embeds is None and phase != pb.common_pb2.PHASE_GENERATION_ONLY:
        raise ValueError("identity-only prompt_embeds is only allowed on generation_only requests")
    msg = pb.request_pb2.PromptEmbeds(
        identity=encode_prompt_embeds_identity(validated, prompt_len=prompt_len)
    )
    if validated.embeds is not None:
        msg.embeds.CopyFrom(encode_tensor(validated.embeds))
    return msg


def decode_prompt_embeds(
    msg: pb.request_pb2.PromptEmbeds,
    *,
    phase: int,
    prompt_len: int,
    decode_tensor: Callable[[pb.common_pb2.TensorRef], object],
) -> PromptEmbeds:
    """Decode and cryptographically verify request_pb2.PromptEmbeds."""
    if not msg.HasField("identity"):
        raise ValueError("Request.prompt_embeds requires identity")
    identity = decode_prompt_embeds_identity(msg.identity, prompt_len=prompt_len)
    if not msg.HasField("embeds"):
        if phase != pb.common_pb2.PHASE_GENERATION_ONLY:
            raise ValueError(
                "identity-only Request.prompt_embeds is only allowed on generation_only requests"
            )
        return identity

    ref = msg.embeds
    if ref.HasField("device") or ref.WhichOneof("location") == "cuda_ipc":
        raise ValueError("Request.prompt_embeds.embeds must be a host tensor")
    if int(ref.dtype) != int(msg.identity.dtype):
        raise ValueError(
            f"Request.prompt_embeds.embeds dtype {int(ref.dtype)} != "
            f"identity dtype {int(msg.identity.dtype)}"
        )
    expected_shape = [identity.num_rows, identity.hidden_size]
    if list(ref.shape) != expected_shape:
        raise ValueError(
            f"Request.prompt_embeds.embeds shape {list(ref.shape)} != expected {expected_shape}"
        )
    tensor = decode_tensor(ref)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"Decoded prompt_embeds tensor must be torch.Tensor, got {type(tensor).__name__}"
        )
    if tensor.device.type != "cpu":
        raise ValueError(f"Decoded prompt_embeds tensor must be on CPU, got {tensor.device}")
    if tensor.dtype != identity.dtype or tuple(tensor.shape) != tuple(expected_shape):
        raise ValueError("Decoded prompt_embeds tensor shape/dtype mismatch")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if not _all_finite(tensor):
        raise ValueError("Decoded prompt_embeds contains non-finite values")
    actual_row_digests = _row_digests(tensor)
    if actual_row_digests != identity.row_digests:
        raise ValueError("Decoded prompt_embeds rows do not match identity.row_digests")
    return PromptEmbeds(
        embeds=tensor,
        positions=identity.positions,
        hidden_size=identity.hidden_size,
        dtype=identity.dtype,
        row_digests=identity.row_digests,
        digest=identity.digest,
        prefillable=True,
    )
