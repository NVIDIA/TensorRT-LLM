# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAP-02 tokenizer fingerprint computation shared by engine control and frontend clients."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Mapping, Sized
from pathlib import Path

from tensorrt_llm._tokenizer_metadata import (
    native_tokenizer_dir,
    tekken_file,
    tokenizer_metadata_source,
)
from tensorrt_llm.contracts.engine.v1 import bindings as pb

__all__ = [
    "FINGERPRINT_FILES",
    "LocalTokenizerFingerprint",
    "compute_local_tokenizer_fingerprint",
]

# Standard tokenizer files included in CAP-02 TokenizerFingerprint.
FINGERPRINT_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "chat_template.json",
)


def _token_ids(value: object) -> list[int]:
    values = value if isinstance(value, (list, tuple)) else [value]
    return [int(v) for v in values if isinstance(v, int) and not isinstance(v, bool)]


def _file_sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_files_sha256(file_hashes: Mapping[str, str]) -> bytes:
    """Canonical 32-byte SHA-256 over sorted (filename, sha256_hex) pairs."""
    if not file_hashes:
        return b""
    h = hashlib.sha256()
    for name in sorted(file_hashes):
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(file_hashes[name].encode("ascii"))
        h.update(b"\n")
    return h.digest()


@dataclasses.dataclass(frozen=True)
class LocalTokenizerFingerprint:
    """Local tokenizer fingerprint matching CAP-02 TokenizerFingerprint."""

    vocab_size: int
    eos_token_ids: tuple[int, ...]
    bos_token_id: int | None
    files_sha256: bytes
    file_hashes: tuple[tuple[str, str], ...] = ()

    def to_proto(self) -> pb.capabilities_pb2.TokenizerFingerprint:
        msg = pb.capabilities_pb2.TokenizerFingerprint(
            vocab_size=self.vocab_size,
            eos_token_ids=list(self.eos_token_ids),
            files_sha256=self.files_sha256,
        )
        if self.bos_token_id is not None:
            msg.bos_token_id = self.bos_token_id
        return msg


def compute_local_tokenizer_fingerprint(
    tokenizer: object,
    model_dir: str | os.PathLike[str] | None = None,
    *,
    tokenizer_dir: str | os.PathLike[str] | None = None,
    generation_eos_token_ids: tuple[int, ...] = (),
) -> LocalTokenizerFingerprint:
    """Compute canonical CAP-02 tokenizer fingerprint from tokenizer, tokenizer_dir, and model_dir."""
    hf_tokenizer = tokenizer_metadata_source(tokenizer)
    if tokenizer_dir is not None or model_dir is not None:
        tokenizer_dir = native_tokenizer_dir(tokenizer) or tokenizer_dir
    vocab_size: int | None = None
    if isinstance(hf_tokenizer, Sized):
        try:
            vocab_size = len(hf_tokenizer)
        except NotImplementedError:
            vocab_size = None
    if vocab_size is None:
        vocab_size = getattr(hf_tokenizer, "vocab_size", None)
        if vocab_size is None:
            get_vocab = getattr(hf_tokenizer, "get_vocab", None)
            vocab_size = (
                len(get_vocab()) if callable(get_vocab) else getattr(hf_tokenizer, "n_vocab", 0)
            )
    eos_ids = set(_token_ids(getattr(hf_tokenizer, "eos_token_id", None)))
    files: dict[str, str] = {}
    tok_root = (
        Path(tokenizer_dir)
        if tokenizer_dir is not None
        else (Path(model_dir) if model_dir is not None else None)
    )
    mdl_root = Path(model_dir) if model_dir is not None else tok_root
    gen_cfg: Path | None = None
    if tok_root is not None:
        candidate = tok_root / "generation_config.json"
        if candidate.is_file():
            gen_cfg = candidate
    if gen_cfg is None and mdl_root is not None and mdl_root != tok_root:
        candidate = mdl_root / "generation_config.json"
        if candidate.is_file():
            gen_cfg = candidate
    if gen_cfg is not None:
        cfg = json.loads(gen_cfg.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            eos_ids.update(_token_ids(cfg.get("eos_token_id")))
    elif generation_eos_token_ids:
        # The frontend may already have loaded the generation config before connecting.
        eos_ids.update(_token_ids(generation_eos_token_ids))
    if tok_root is not None:
        tekken = tekken_file(tokenizer)
        if tekken is not None:
            files["tekken.json"] = _file_sha256_hex(tekken)
        for name in FINGERPRINT_FILES:
            path = tok_root / name
            if path.is_file():
                files[name] = _file_sha256_hex(path)
    bos_raw = getattr(hf_tokenizer, "bos_token_id", None)
    bos = (
        int(bos_raw)
        if isinstance(bos_raw, int) and not isinstance(bos_raw, bool) and 0 <= bos_raw < (1 << 31)
        else None
    )
    return LocalTokenizerFingerprint(
        vocab_size=int(vocab_size),
        eos_token_ids=tuple(sorted(eos_ids)),
        bos_token_id=bos,
        files_sha256=_canonical_files_sha256(files),
        file_hashes=tuple(sorted(files.items())),
    )
