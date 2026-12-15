# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capability cache, ParamDomain validation, and CAP-02 tokenizer fingerprint verification."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sized
from pathlib import Path
from typing import cast

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

from .errors import EngineStartupError, EngineValidationError

__all__ = [
    "CapabilityCache",
    "EngineParallelism",
    "FINGERPRINT_FILES",
    "FingerprintMismatch",
    "LocalTokenizerFingerprint",
    "check_param_domain",
    "compare_tokenizer_fingerprint",
    "compute_local_tokenizer_fingerprint",
    "describe_param_domain",
    "param_domain_accepts",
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

    def to_proto(self) -> ProtoMessage:
        msg = pb.capabilities_pb2.TokenizerFingerprint(
            vocab_size=self.vocab_size,
            eos_token_ids=list(self.eos_token_ids),
            files_sha256=self.files_sha256,
        )
        if self.bos_token_id is not None:
            msg.bos_token_id = self.bos_token_id
        return msg


@dataclasses.dataclass(frozen=True)
class FingerprintMismatch:
    item: str
    local: object
    engine: object

    def __str__(self) -> str:
        return f"{self.item}: serve={self.local!r} engine={self.engine!r}"


def compute_local_tokenizer_fingerprint(
    tokenizer: object,
    model_dir: str | os.PathLike[str] | None = None,
    *,
    tokenizer_dir: str | os.PathLike[str] | None = None,
    generation_eos_token_ids: tuple[int, ...] = (),
) -> LocalTokenizerFingerprint:
    """Compute canonical CAP-02 tokenizer fingerprint from tokenizer, tokenizer_dir, and model_dir."""
    hf_tokenizer = getattr(tokenizer, "tokenizer", None)
    if hf_tokenizer is None:
        hf_tokenizer = tokenizer
    if isinstance(hf_tokenizer, Sized):
        vocab_size = len(hf_tokenizer)
    else:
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
        for name in FINGERPRINT_FILES:
            path = tok_root / name
            if path.is_file():
                files[name] = _file_sha256_hex(path)
    bos_raw = getattr(hf_tokenizer, "bos_token_id", None)
    bos = int(bos_raw) if isinstance(bos_raw, int) and not isinstance(bos_raw, bool) else None
    return LocalTokenizerFingerprint(
        vocab_size=int(vocab_size),
        eos_token_ids=tuple(sorted(eos_ids)),
        bos_token_id=bos,
        files_sha256=_canonical_files_sha256(files),
        file_hashes=tuple(sorted(files.items())),
    )


def compare_tokenizer_fingerprint(
    local: LocalTokenizerFingerprint,
    engine_proto: ProtoMessage | None,
) -> list[FingerprintMismatch]:
    """Compare LocalTokenizerFingerprint with capabilities_pb2.TokenizerFingerprint."""
    mismatches: list[FingerprintMismatch] = []
    if engine_proto is None:
        return mismatches
    if engine_proto.vocab_size and local.vocab_size != int(engine_proto.vocab_size):
        mismatches.append(
            FingerprintMismatch("vocab_size", local.vocab_size, int(engine_proto.vocab_size))
        )
    engine_eos = tuple(sorted({int(x) for x in engine_proto.eos_token_ids}))
    if engine_eos and local.eos_token_ids != engine_eos:
        mismatches.append(FingerprintMismatch("eos_token_ids", local.eos_token_ids, engine_eos))
    engine_bos = int(engine_proto.bos_token_id) if engine_proto.HasField("bos_token_id") else None
    if engine_bos is not None and local.bos_token_id != engine_bos:
        mismatches.append(FingerprintMismatch("bos_token_id", local.bos_token_id, engine_bos))
    if engine_proto.files_sha256:
        if not local.files_sha256:
            mismatches.append(
                FingerprintMismatch(
                    "files_sha256",
                    "",
                    bytes(engine_proto.files_sha256).hex(),
                )
            )
        elif bytes(local.files_sha256) != bytes(engine_proto.files_sha256):
            mismatches.append(
                FingerprintMismatch(
                    "files_sha256",
                    local.files_sha256.hex(),
                    bytes(engine_proto.files_sha256).hex(),
                )
            )
    return mismatches


def _float_equal(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def describe_param_domain(domain: ProtoMessage | None) -> str:
    """Human-readable description of a *ParamDomain proto message."""
    if domain is None:
        return "unsupported"
    kind = int(domain.kind)
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
        return "unsupported"
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY:
        return "any valid value"
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE:
        lo = domain.min_value if domain.HasField("min_value") else "-inf"
        hi = domain.max_value if domain.HasField("max_value") else "+inf"
        lb = "(" if getattr(domain, "min_exclusive", False) else "["
        rb = ")" if getattr(domain, "max_exclusive", False) else "]"
        return f"{lb}{lo}, {hi}{rb}"
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES:
        return f"one of {list(domain.values)}"
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
        vals = list(domain.values)
        if not vals and domain.HasField("default_value"):
            vals = [domain.default_value]
        return f"no-effect value only ({vals})"
    return f"unknown domain kind {kind}"


def check_param_domain(
    field_name: str,
    value: int | float,
    domain: ProtoMessage | None,
    *,
    is_float: bool = False,
) -> None:
    """Validate `value` against a *ParamDomain proto message; raise EngineValidationError on mismatch."""
    if isinstance(value, bool) or (is_float and not math.isfinite(float(value))):
        raise EngineValidationError(
            f"{field_name} must be a finite number, got {value!r}",
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            field=field_name,
        )
    if domain is None:
        raise EngineValidationError(
            f"{field_name}={value!r} is not supported by this engine",
            code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            field=field_name,
        )
    kind = int(domain.kind)
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
        raise EngineValidationError(
            f"{field_name}={value!r} is not supported by this engine",
            code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            field=field_name,
        )
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY:
        return
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value"):
            lo = domain.min_value
            if getattr(domain, "min_exclusive", False):
                if not (value > lo):
                    raise EngineValidationError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}",
                        code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        field=field_name,
                    )
            else:
                if not (value >= lo):
                    raise EngineValidationError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}",
                        code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        field=field_name,
                    )
        if domain.HasField("max_value"):
            hi = domain.max_value
            if getattr(domain, "max_exclusive", False):
                if not (value < hi):
                    raise EngineValidationError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}",
                        code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        field=field_name,
                    )
            else:
                if not (value <= hi):
                    raise EngineValidationError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}",
                        code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        field=field_name,
                    )
        return
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES:
        allowed = list(domain.values)
        ok = (
            any(_float_equal(value, v) for v in allowed)
            if is_float
            else any(int(value) == int(v) for v in allowed)
        )
        if not ok:
            raise EngineValidationError(
                f"{field_name}={value!r} is not accepted by this engine (allowed: {allowed})",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field=field_name,
            )
        return
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
        allowed = list(domain.values)
        if not allowed and domain.HasField("default_value"):
            allowed = [domain.default_value]
        ok = (
            any(_float_equal(value, v) for v in allowed)
            if is_float
            else any(int(value) == int(v) for v in allowed)
        )
        if not ok:
            raise EngineValidationError(
                f"{field_name}={value!r} is not supported by this engine "
                f"(only no-effect value {allowed} is accepted)",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field=field_name,
            )
        return
    raise EngineValidationError(
        f"{field_name} has unknown engine ParamDomainKind={kind}",
        code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        field=field_name,
    )


def param_domain_accepts(
    field_name: str,
    value: int | float,
    domain: ProtoMessage | None,
    *,
    is_float: bool = False,
) -> bool:
    """Return True if ``value`` is accepted by ``domain`` without raising."""
    try:
        check_param_domain(field_name, value, domain, is_float=is_float)
        return True
    except ValueError:
        return False


_GUIDED_ONEOF_TO_CAP_KIND: dict[str, int] = {
    "json_schema": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
    "json_object": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
    "regex": pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
    "ebnf_grammar": pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
    "structural_tag": pb.capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
    "choice": pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
}


@dataclasses.dataclass(frozen=True)
class EngineParallelism:
    """Engine-reported parallelism and scheduling support.

    Missing dimensions are unknown. Explicitly disabled attention DP has one
    rank, even if the engine does not report an attention DP size.
    """

    tp: int | None
    pp: int | None
    cp: int | None
    attention_dp_size: int | None
    dp_targeting: bool

    @classmethod
    def from_capabilities(cls, caps: pb.capabilities_pb2.Capabilities) -> EngineParallelism:
        """Read topology and the independent rank-targeting flag from engine capabilities."""
        dp_targeting = bool(caps.HasField("sched") and caps.sched.dp_targeting)
        if not caps.HasField("parallel"):
            return cls(None, None, None, None, dp_targeting)
        parallel = caps.parallel
        dp_size = (parallel.attention_dp_size or None) if parallel.attention_dp_enabled else 1
        return cls(
            parallel.tp or None, parallel.pp or None, parallel.cp or None, dp_size, dp_targeting
        )

    @property
    def supports_dp_targeting(self) -> bool:
        """Whether the engine accepts rank hints and supplies their valid range."""
        return self.dp_targeting and self.attention_dp_size is not None

    @property
    def omit_dp_hints(self) -> bool:
        """Whether a rank-zero hint is redundant on a single non-targetable rank."""
        return not self.dp_targeting and self.attention_dp_size == 1


class CapabilityCache:
    """Caches engine Capabilities snapshot and validates aggregated Requests pre-submit."""

    def __init__(self, capabilities: ProtoMessage | None = None) -> None:
        self._caps = (
            cast("pb.capabilities_pb2.Capabilities", capabilities)
            if capabilities is not None
            else pb.capabilities_pb2.Capabilities()
        )

    @property
    def capabilities(self) -> pb.capabilities_pb2.Capabilities:
        return self._caps

    @property
    def parallelism(self) -> EngineParallelism:
        """Return the topology of the current capabilities snapshot."""
        return EngineParallelism.from_capabilities(self._caps)

    @property
    def supports_cache_salt(self) -> bool:
        """Whether the engine supports isolating prefix reuse with a cache salt."""
        caps = self._caps
        return bool(caps.HasField("kv") and caps.kv.cache_salt)

    @property
    def supports_conversation_id(self) -> bool:
        """Whether the scheduler accepts a conversation ID on the wire."""
        caps = self._caps
        return bool(caps.HasField("sched") and caps.sched.conversation_id)

    @property
    def guided_modes(self) -> frozenset[str]:
        """Return guided request field names supported by the current engine."""
        kinds = set(self._caps.guided.kinds)
        return frozenset(name for name, kind in _GUIDED_ONEOF_TO_CAP_KIND.items() if kind in kinds)

    @property
    def model(self) -> pb.capabilities_pb2.ModelCapabilities:
        return self._caps.model

    @property
    def engine_name(self) -> str:
        return self._caps.model.engine_name or "trtllm-engine"

    def update(self, capabilities: ProtoMessage) -> None:
        """Replace cached Capabilities snapshot (on handshake, GetInfo, or CAPABILITIES_CHANGED)."""
        self._caps = cast("pb.capabilities_pb2.Capabilities", capabilities)

    def has_tokenizer_fingerprint(self, *, verify_files: bool = True) -> bool:
        """Return whether the cached engine snapshot contains any tokenizer field to verify."""
        caps = self._caps
        if not caps.HasField("tokenizer"):
            return False
        eng_fp = caps.tokenizer
        return bool(
            eng_fp.vocab_size
            or eng_fp.eos_token_ids
            or (verify_files and eng_fp.files_sha256)
            or eng_fp.HasField("bos_token_id")
        )

    @staticmethod
    def fingerprint_local_tokenizer(
        tokenizer: object,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        tokenizer_dir: str | os.PathLike[str] | None = None,
        strict: bool = True,
        verify_files: bool = True,
        generation_eos_token_ids: tuple[int, ...] = (),
    ) -> LocalTokenizerFingerprint | None:
        """Compute local CAP-02 tokenizer fingerprint with optional file-hashing disabled."""
        try:
            return compute_local_tokenizer_fingerprint(
                tokenizer,
                model_dir if verify_files else None,
                tokenizer_dir=tokenizer_dir if verify_files else None,
                generation_eos_token_ids=() if verify_files else generation_eos_token_ids,
            )
        except (NotImplementedError, OSError, TypeError, ValueError) as exc:
            if strict:
                raise EngineStartupError(
                    f"Tokenizer fingerprint check failed: cannot fingerprint local tokenizer: {exc}"
                ) from exc
            return None

    def verify_local_tokenizer_fingerprint(
        self,
        local_fp: LocalTokenizerFingerprint,
        *,
        strict: bool = True,
        verify_files: bool = True,
    ) -> list[FingerprintMismatch]:
        """Compare a precomputed local fingerprint against the current cached engine snapshot."""
        if not self.has_tokenizer_fingerprint(verify_files=verify_files):
            return []
        mismatches = compare_tokenizer_fingerprint(local_fp, self._caps.tokenizer)
        if not verify_files:
            mismatches = [m for m in mismatches if m.item != "files_sha256"]
        if mismatches and strict:
            detail = "; ".join(str(m) for m in mismatches)
            raise EngineStartupError(
                f"Tokenizer fingerprint mismatch with engine {self.engine_name!r}: {detail}"
            )
        return mismatches

    def check_tokenizer_fingerprint(
        self,
        tokenizer: object,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        tokenizer_dir: str | os.PathLike[str] | None = None,
        strict: bool = True,
        verify_files: bool = True,
        generation_eos_token_ids: tuple[int, ...] = (),
    ) -> list[FingerprintMismatch]:
        """Verify local tokenizer against CAP-02 TokenizerFingerprint.

        With ``verify_files=False``, include the loaded generation config's EOS IDs without
        reading either directory. Strict checks raise EngineStartupError on errors or mismatches.
        """
        if not self.has_tokenizer_fingerprint(verify_files=verify_files):
            return []
        local_fp = self.fingerprint_local_tokenizer(
            tokenizer,
            model_dir,
            tokenizer_dir=tokenizer_dir,
            strict=strict,
            verify_files=verify_files,
            generation_eos_token_ids=generation_eos_token_ids,
        )
        if local_fp is None:
            return []
        return self.verify_local_tokenizer_fingerprint(
            local_fp,
            strict=strict,
            verify_files=verify_files,
        )

    def validate_request(self, req: ProtoMessage, *, max_request_bytes: int = 0) -> None:
        """Synchronous pre-submit capability and domain validation.

        Raises:
            EngineValidationError: Subclass of both ``EngineRequestError`` (``RequestError``)
                and ``ValueError``, mapped to HTTP 400 across OpenAIServer and Dynamo.
        """
        caps = self._caps

        if not req.HasField("handle"):
            raise EngineValidationError("request.handle is required", field="handle")
        if not req.prompt_tokens:
            raise EngineValidationError("prompt_tokens must be non-empty", field="prompt_tokens")
        if max_request_bytes > 0:
            req_size = req.ByteSize()
            if req_size > max_request_bytes:
                raise EngineValidationError(
                    f"Request serialized size {req_size} exceeds session limit "
                    f"max_request_bytes={max_request_bytes}"
                )

        req_phase = int(getattr(req, "phase"))
        if req_phase != pb.common_pb2.PHASE_AGGREGATED:
            raise EngineValidationError(
                f"phase={req_phase} is not supported (only aggregated requests are enabled)",
                code=pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
                field="phase",
            )
        if req.HasField("disagg"):
            raise EngineValidationError(
                "disaggregated requests are not supported on this engine client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="disagg",
            )
        if req.HasField("lora"):
            raise EngineValidationError(
                "lora is not supported by this engine",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="lora",
            )
        if req.HasField("mm"):
            mm = req.mm
            if mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE:
                raise EngineValidationError(
                    "multimodal input is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="mm",
                )
            if (
                mm.media
                or mm.items
                or mm.model_inputs
                or mm.embeddings
                or mm.HasField("io_options")
                or mm.HasField("processor_options")
                or mm.HasField("item_metadata")
            ):
                raise EngineValidationError(
                    "multimodal payload fields must not be set when mm.mode=MULTIMODAL_MODE_NONE",
                    field="mm",
                )
        if req.encoder_input_tokens:
            if not (caps.HasField("model") and caps.model.is_encoder_decoder):
                raise EngineValidationError(
                    "encoder_input_tokens is only supported on encoder-decoder models",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="encoder_input_tokens",
                )

        vocab_limit = caps.model.vocab_size
        for tok in req.prompt_tokens:
            if tok < 0:
                raise EngineValidationError(
                    f"prompt token id {tok} must be non-negative", field="prompt_tokens"
                )
            if vocab_limit > 0 and tok >= vocab_limit:
                raise EngineValidationError(
                    f"prompt token id {tok} is out of vocab range [0, {vocab_limit})",
                    field="prompt_tokens",
                )

        if caps.HasField("model"):
            model_caps = caps.model
            cp_size = (
                max(1, int(caps.parallel.cp))
                if caps.HasField("parallel") and caps.parallel.cp
                else 1
            )
            prompt_len = len(req.prompt_tokens)
            max_seq_len = int(model_caps.max_seq_len)
            if max_seq_len > 0 and prompt_len >= max_seq_len:
                raise EngineValidationError(
                    f"This model's maximum context length is {max_seq_len} tokens. "
                    f"However, your messages resulted in {prompt_len} tokens.",
                    code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                    field="prompt_tokens",
                )
            eff_prompt = (prompt_len + cp_size - 1) // cp_size
            max_num_tokens = int(model_caps.max_num_tokens)
            if (
                not model_caps.chunked_prefill
                and max_num_tokens > 0
                and eff_prompt > max_num_tokens
            ):
                raise EngineValidationError(
                    f"prompt length {prompt_len} exceeds max_num_tokens "
                    f"{max_num_tokens} without chunked_prefill",
                    code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                    field="prompt_tokens",
                )

        if not req.HasField("stop") or not req.stop.HasField("end_id"):
            raise EngineValidationError("stop.end_id is required", field="stop.end_id")
        stop = req.stop
        if stop.HasField("max_tokens") and stop.max_tokens < 1:
            raise EngineValidationError(
                f"stop.max_tokens must be >= 1, got {stop.max_tokens}",
                field="stop.max_tokens",
            )
        sc = caps.stop if caps.HasField("stop") else None
        if stop.HasField("min_tokens"):
            if sc is None or not sc.HasField("min_tokens"):
                raise EngineValidationError(
                    "stop.min_tokens is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="stop.min_tokens",
                )
            check_param_domain("stop.min_tokens", stop.min_tokens, sc.min_tokens)
        if stop.sequences:
            max_seqs = int(sc.max_sequences) if sc is not None else 0
            if max_seqs == 0:
                raise EngineValidationError(
                    "stop.sequences is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="stop.sequences",
                )
            if len(stop.sequences) > max_seqs:
                raise EngineValidationError(
                    f"stop.sequences has {len(stop.sequences)} entries, max is {max_seqs}",
                    field="stop.sequences",
                )
            max_seq_len_stop = int(sc.max_sequence_len) if sc is not None else 0
            for i, seq in enumerate(stop.sequences):
                if not seq.tokens:
                    raise EngineValidationError(
                        f"stop.sequences[{i}] must be non-empty",
                        field="stop.sequences",
                    )
                if max_seq_len_stop > 0 and len(seq.tokens) > max_seq_len_stop:
                    raise EngineValidationError(
                        f"stop.sequences[{i}] length {len(seq.tokens)} > max {max_seq_len_stop}",
                        field="stop.sequences",
                    )
        if stop.bad_sequences:
            if sc is None or not sc.bad_sequences:
                raise EngineValidationError(
                    "stop.bad_sequences is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="stop.bad_sequences",
                )
            max_bad = int(sc.max_bad_sequences or sc.max_sequences)
            if max_bad > 0 and len(stop.bad_sequences) > max_bad:
                raise EngineValidationError(
                    f"stop.bad_sequences has {len(stop.bad_sequences)} entries, max is {max_bad}",
                    field="stop.bad_sequences",
                )
            max_bad_len = int(sc.max_bad_sequence_len or sc.max_sequence_len)
            for i, seq in enumerate(stop.bad_sequences):
                if not seq.tokens:
                    raise EngineValidationError(
                        f"stop.bad_sequences[{i}] must be non-empty",
                        field="stop.bad_sequences",
                    )
                if max_bad_len > 0 and len(seq.tokens) > max_bad_len:
                    raise EngineValidationError(
                        f"stop.bad_sequences[{i}] length {len(seq.tokens)} > max {max_bad_len}",
                        field="stop.bad_sequences",
                    )

        self._validate_sampling(req)
        self._validate_output_options(req)

        if req.logits_processors:
            registered = set(caps.proc.registered_names) if caps.HasField("proc") else set()
            for name in req.logits_processors:
                if name not in registered:
                    raise EngineValidationError(
                        f"logits_processors entry {name!r} is not registered by this engine",
                        code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                        field="logits_processors",
                    )

        if req.HasField("guided"):
            gkind = req.guided.WhichOneof("kind")
            if gkind is not None:
                cap_kind = _GUIDED_ONEOF_TO_CAP_KIND.get(gkind, 0)
                allowed_kinds = set(caps.guided.kinds) if caps.HasField("guided") else set()
                if cap_kind not in allowed_kinds:
                    raise EngineValidationError(
                        f"guided_decoding guided.{gkind} is not supported by this engine",
                        code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                        field=f"guided.{gkind}",
                    )
                if gkind == "json_object" and not req.guided.json_object:
                    raise EngineValidationError(
                        "guided.json_object must be true when set",
                        field="guided.json_object",
                    )

        self._validate_scheduling(req)
        self._validate_kv(req)

    def _validate_sampling(self, req: ProtoMessage) -> None:
        if not req.HasField("sampling"):
            return
        caps = self._caps
        sc = caps.sampling if caps.HasField("sampling") else None
        sp = req.sampling

        num_seq = int(sp.num_sequences) if sp.num_sequences else 1
        beam_w = int(sp.beam_width) if sp.beam_width else 1
        use_beam_search = bool(sp.use_beam_search) if sp.HasField("use_beam_search") else False
        if use_beam_search or beam_w > 1 or bool(sp.beam_width_array):
            if use_beam_search:
                beam_reject_field = "sampling.use_beam_search"
            elif beam_w > 1:
                beam_reject_field = "sampling.beam_width"
            else:
                beam_reject_field = "sampling.beam_width_array"
            raise EngineValidationError(
                "beam search is not supported by this engine client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field=beam_reject_field,
            )
        if sp.HasField("num_return_beams"):
            raise EngineValidationError(
                "sampling.num_return_beams is not supported without beam search",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="sampling.num_return_beams",
            )
        for beam_field in ("length_penalty", "early_stopping", "beam_search_diversity_rate"):
            if sp.HasField(beam_field):
                raise EngineValidationError(
                    f"sampling.{beam_field} is a beam-search parameter and is not supported by this engine client",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field=f"sampling.{beam_field}",
                )

        max_num_seq = max(1, int(sc.max_num_sequences)) if sc is not None else 1
        if num_seq > max_num_seq:
            raise EngineValidationError(
                f"sampling.num_sequences={num_seq} exceeds engine max_num_sequences={max_num_seq}",
                field="sampling.num_sequences",
            )

        for req_f in (
            "temperature",
            "top_p",
            "top_p_decay",
            "top_p_min",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        ):
            if sp.HasField(req_f):
                dom = getattr(sc, req_f) if (sc is not None and sc.HasField(req_f)) else None
                check_param_domain(f"sampling.{req_f}", getattr(sp, req_f), dom, is_float=True)

        for req_f in (
            "top_k",
            "top_p_reset_ids",
            "seed",
            "prompt_ignore_length",
            "no_repeat_ngram_size",
        ):
            if sp.HasField(req_f):
                dom = getattr(sc, req_f) if (sc is not None and sc.HasField(req_f)) else None
                check_param_domain(f"sampling.{req_f}", getattr(sp, req_f), dom, is_float=False)

        if sp.logit_bias:
            if sc is None or not (sc.HasField("logit_bias") and sc.logit_bias.supported):
                raise EngineValidationError(
                    "sampling.logit_bias is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sampling.logit_bias",
                )
            if sc.logit_bias.max_entries > 0 and len(sp.logit_bias) > sc.logit_bias.max_entries:
                raise EngineValidationError(
                    f"sampling.logit_bias has {len(sp.logit_bias)} entries, max is "
                    f"{sc.logit_bias.max_entries}",
                    field="sampling.logit_bias",
                )
            vocab_limit = (
                int(caps.model.vocab_size)
                if caps.HasField("model") and caps.model.vocab_size > 0
                else 0
            )
            seen_ids: set[int] = set()
            for entry in sp.logit_bias:
                tid = int(entry.token_id)
                if tid in seen_ids:
                    raise EngineValidationError(
                        f"Duplicate token_id {tid} in sampling.logit_bias",
                        field="sampling.logit_bias",
                    )
                seen_ids.add(tid)
                if tid < 0 or (vocab_limit > 0 and tid >= vocab_limit):
                    raise EngineValidationError(
                        f"sampling.logit_bias token_id {tid} is outside [0, {vocab_limit})",
                        field="sampling.logit_bias",
                    )
                if not math.isfinite(entry.bias) or not (-100.0 <= entry.bias <= 100.0):
                    raise EngineValidationError(
                        f"sampling.logit_bias bias {entry.bias} must be finite in [-100, 100]",
                        field="sampling.logit_bias",
                    )

        if sp.logprobs_mode != pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED:
            valid_modes = list(caps.logprobs.modes) if caps.HasField("logprobs") else []
            if int(sp.logprobs_mode) not in valid_modes:
                raise EngineValidationError(
                    f"sampling.logprobs_mode={sp.logprobs_mode} is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sampling.logprobs_mode",
                )

    def _validate_output_options(self, req: ProtoMessage) -> None:
        if not req.HasField("output"):
            return
        caps = self._caps
        out = req.output
        caps_lp = caps.logprobs if caps.HasField("logprobs") else None
        if out.HasField("logprobs"):
            if caps_lp is None or not caps_lp.HasField("max_top_k"):
                raise EngineValidationError(
                    "output.logprobs is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.logprobs",
                )
            if out.logprobs > caps_lp.max_top_k:
                raise EngineValidationError(
                    f"output.logprobs={out.logprobs} exceeds engine max_top_k={caps_lp.max_top_k}",
                    field="output.logprobs",
                )
        # Unset generation rank defaults to true and is inherited by prompt logprobs.
        rank = out.logprob_rank if out.HasField("logprob_rank") else True
        if rank and (out.HasField("logprobs") or out.HasField("logprob_rank")):
            if caps_lp is None or not caps_lp.rank:
                raise EngineValidationError(
                    "output.logprob_rank is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.logprob_rank",
                )
        if out.HasField("prompt_logprobs"):
            if caps_lp is None or not (caps_lp.HasField("prompt") and caps_lp.prompt.supported):
                raise EngineValidationError(
                    "output.prompt_logprobs is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.prompt_logprobs",
                )
            if out.prompt_logprobs > caps_lp.prompt.max_top_k:
                raise EngineValidationError(
                    f"output.prompt_logprobs={out.prompt_logprobs} exceeds engine max_top_k="
                    f"{caps_lp.prompt.max_top_k}",
                    field="output.prompt_logprobs",
                )
        prompt_rank = out.prompt_logprob_rank if out.HasField("prompt_logprob_rank") else rank
        if prompt_rank and (out.HasField("prompt_logprobs") or out.HasField("prompt_logprob_rank")):
            if caps_lp is None or not caps_lp.rank:
                raise EngineValidationError(
                    "output.prompt_logprob_rank is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.prompt_logprob_rank",
                )
        if out.HasField("tensors"):
            raise EngineValidationError(
                "output tensor delivery is not supported on this engine client",
                code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                field="output.tensors",
            )
        if out.HasField("metrics"):
            m = out.metrics
            mc = caps.metrics if caps.HasField("metrics") else None
            if m.perf and not (mc and mc.perf):
                raise EngineValidationError(
                    "output.metrics.perf is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.metrics.perf",
                )
            if m.time_breakdown and not (mc and mc.time_breakdown):
                raise EngineValidationError(
                    "output.metrics.time_breakdown is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.metrics.time_breakdown",
                )
            if m.decoding_stats and not (mc and mc.decoding_stats):
                raise EngineValidationError(
                    "output.metrics.decoding_stats is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.metrics.decoding_stats",
                )
        if out.return_expanded_prompt:
            mm_modes = list(caps.mm.modes) if caps.HasField("mm") else []
            if pb.request_pb2.MULTIMODAL_MODE_MEDIA not in mm_modes:
                raise EngineValidationError(
                    "output.return_expanded_prompt is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="output.return_expanded_prompt",
                )

    def _validate_scheduling(self, req: ProtoMessage) -> None:
        caps = self._caps
        sc = caps.sched if caps.HasField("sched") else None
        if req.HasField("queue_age_us"):
            if sc is None or not sc.queue_age:
                raise EngineValidationError(
                    "queue_age_us is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="queue_age_us",
                )
        if not req.HasField("sched"):
            return
        sched = req.sched
        if sched.HasField("priority"):
            if sc is None or not (sc.HasField("priority") and sc.priority.supported):
                raise EngineValidationError(
                    "sched.priority is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.priority",
                )
            if not math.isfinite(sched.priority) or not (0.0 <= sched.priority <= 1.0):
                raise EngineValidationError(
                    f"sched.priority must be in [0, 1], got {sched.priority}",
                    field="sched.priority",
                )
        if sched.HasField("attention_dp_rank"):
            if sc is None or not sc.dp_targeting:
                raise EngineValidationError(
                    "sched.attention_dp_rank is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.attention_dp_rank",
                )
            dp_size = EngineParallelism.from_capabilities(caps).attention_dp_size
            if dp_size is not None and sched.attention_dp_rank >= dp_size:
                raise EngineValidationError(
                    f"sched.attention_dp_rank must be in [0, {dp_size}), "
                    f"got {sched.attention_dp_rank}",
                    field="sched.attention_dp_rank",
                )
        if sched.HasField("attention_dp_relax"):
            if sc is None or not sc.dp_targeting:
                raise EngineValidationError(
                    "sched.attention_dp_relax is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.attention_dp_relax",
                )
        if sched.agent_hierarchy:
            if sc is None or not sc.agent_hierarchy:
                raise EngineValidationError(
                    "sched.agent_hierarchy is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.agent_hierarchy",
                )
        if sched.HasField("subagent_affinity_id"):
            if sc is None or not sc.subagent_affinity:
                raise EngineValidationError(
                    "sched.subagent_affinity_id is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.subagent_affinity_id",
                )
        if sched.HasField("conversation_id"):
            if sc is None or not sc.conversation_id:
                raise EngineValidationError(
                    "sched.conversation_id is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="sched.conversation_id",
                )

    def _validate_kv(self, req: ProtoMessage) -> None:
        if not req.HasField("kv"):
            return
        caps = self._caps
        kc = caps.kv if caps.HasField("kv") else None
        kv = req.kv
        if kv.HasField("cache_salt"):
            if kc is None or not kc.cache_salt:
                raise EngineValidationError(
                    "kv.cache_salt is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="kv.cache_salt",
                )
            if len(kv.cache_salt.encode("utf-8")) > 256:
                raise EngineValidationError(
                    "kv.cache_salt must be <= 256 bytes",
                    field="kv.cache_salt",
                )
        if kv.HasField("retention"):
            if kc is None or not kc.retention:
                raise EngineValidationError(
                    "kv.retention is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="kv.retention",
                )
        if kv.HasField("hints"):
            if kc is None or not (kc.HasField("hints") and bool(kc.hints.versions)):
                raise EngineValidationError(
                    "kv.hints is not supported by this engine",
                    code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
                    field="kv.hints",
                )
            allowed_versions = list(kc.hints.versions)
            if kv.hints.protocol_version not in allowed_versions:
                raise EngineValidationError(
                    f"kv.hints.protocol_version {kv.hints.protocol_version!r} is not supported "
                    "by this engine",
                    field="kv.hints.protocol_version",
                )
            max_hb = int(kc.hints.max_bytes)
            if max_hb > 0 and kv.hints.ByteSize() > max_hb:
                raise EngineValidationError(
                    f"kv.hints size {kv.hints.ByteSize()} exceeds max_bytes={max_hb}",
                    field="kv.hints",
                )
