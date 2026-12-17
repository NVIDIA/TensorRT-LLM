# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capability cache, ParamDomain validation, and CAP-02 tokenizer fingerprint verification."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, Sized
from pathlib import Path
from typing import Literal, NoReturn, cast

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

from .errors import (
    EngineRequestError,
    EngineStartupError,
    EngineValidationError,
    error_code_to_public_message,
)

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
    "prompt_tail_omission_blocker",
    "validate_disagg_integrity",
    "validate_pd_peer_pair",
    "validate_reconnect_compatibility",
    "validate_server_role",
]

logger = logging.getLogger(__name__)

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

_DISAGG_PHASES: frozenset[int] = frozenset(
    (pb.common_pb2.PHASE_CONTEXT_ONLY, pb.common_pb2.PHASE_GENERATION_ONLY)
)
_VALID_PHASES: frozenset[int] = _DISAGG_PHASES | frozenset((pb.common_pb2.PHASE_AGGREGATED,))
_VALID_SCHEDULE_STYLES: frozenset[int] = frozenset(
    (pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST, pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
)
_VALID_INTEGRITY_SCHEMES: frozenset[int] = frozenset(
    (pb.capabilities_pb2.INTEGRITY_SCHEME_NONE, pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256)
)
_GEN_FIRST_HANDOFF_FIELDS: frozenset[str] = frozenset(
    (
        "disagg_request_id",
        "ctx_instance_id",
        "ctx_dp_rank",
        "ctx_endpoint",
        "transfer_backend",
        "schedule_style",
        "rendezvous_ticket",
    )
)
_ROLE_TO_REQUIRED_PHASE: dict[str, int] = {
    "context": pb.common_pb2.PHASE_CONTEXT_ONLY,
    "context_only": pb.common_pb2.PHASE_CONTEXT_ONLY,
    "generation": pb.common_pb2.PHASE_GENERATION_ONLY,
    "generation_only": pb.common_pb2.PHASE_GENERATION_ONLY,
    "aggregated": pb.common_pb2.PHASE_AGGREGATED,
    "context_and_generation": pb.common_pb2.PHASE_AGGREGATED,
}


def _fail_validation(
    field: str | None, message: str, code: int = pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
) -> NoReturn:
    raise EngineValidationError(message, code=code, field=field)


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
    """Caches engine Capabilities snapshot and validates Requests pre-submit."""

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
    def supports_queue_age(self) -> bool:
        return bool(self._caps.sched.queue_age)

    @property
    def disagg(self) -> pb.capabilities_pb2.DisaggCapabilities:
        return self._caps.disagg

    @property
    def disagg_instance_id(self) -> str:
        return str(self._caps.disagg.instance_id)

    @property
    def disagg_phases(self) -> frozenset[int]:
        return frozenset(int(p) for p in self._caps.disagg.phases)

    @property
    def disagg_transfer_backend(self) -> str:
        return str(self._caps.disagg.transfer_backend).strip()

    @property
    def disagg_schedule_styles(self) -> frozenset[int]:
        return frozenset(
            int(s) for s in self._caps.disagg.schedule_styles if int(s) in _VALID_SCHEDULE_STYLES
        )

    @property
    def supports_disagg(self) -> bool:
        return bool(self.disagg_transfer_backend and (self.disagg_phases & _DISAGG_PHASES))

    @property
    def supports_disagg_release(self) -> bool:
        return bool(self._caps.disagg.supports_release)

    @property
    def disagg_max_handoff_bytes(self) -> int:
        return int(self._caps.disagg.max_handoff_bytes)

    @property
    def supports_disagg_queue_age(self) -> bool:
        return bool(self._caps.disagg.queue_age)

    @property
    def disagg_rendezvous_tickets(self) -> tuple[pb.disagg_pb2.RendezvousTicket, ...]:
        if not self._caps.HasField("disagg"):
            return ()
        return tuple(self._caps.disagg.rendezvous)

    @property
    def kv_events_mode(self) -> int:
        if not self._caps.HasField("kv") or not self._caps.kv.HasField("events"):
            return int(pb.capabilities_pb2.KV_EVENTS_MODE_NONE)
        return int(self._caps.kv.events.mode)

    @property
    def kv_events_buffer_max(self) -> int:
        if not self._caps.HasField("kv") or not self._caps.kv.HasField("events"):
            return 0
        return int(self._caps.kv.events.buffer_max)

    @property
    def supports_kv_events(self) -> bool:
        return self.kv_events_mode != int(pb.capabilities_pb2.KV_EVENTS_MODE_NONE)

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

    def validate_server_role(self, expected_role: str) -> None:
        """Validate that the cached capabilities satisfy ``expected_role``."""
        validate_server_role(self._caps, expected_role)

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
            EngineRequestError: Raised with ``ERROR_CODE_DISAGG_UNAVAILABLE`` (HTTP 503) when a
                phased request targets an engine whose advertised ``transfer_backend`` is empty.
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

        req_msg = cast("pb.request_pb2.Request", req)
        req_phase, disagg_style, kv_handoff = self._validate_phase_and_disagg(req_msg)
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
            if req_phase == pb.common_pb2.PHASE_GENERATION_ONLY and req_msg.HasField("disagg"):
                prompt_len += int(req_msg.disagg.prompt_tail_omitted_tokens)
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
                req_phase != pb.common_pb2.PHASE_GENERATION_ONLY
                and not model_caps.chunked_prefill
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
            if stop.HasField("max_tokens") and stop.min_tokens > stop.max_tokens:
                _fail_validation("stop.min_tokens", f"min_tokens > max_tokens ({stop.max_tokens})")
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

        self._validate_sampling(req, req_phase=req_phase)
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

        self._validate_scheduling(req_msg, req_phase=req_phase, disagg_style=disagg_style)
        self._validate_kv(req)
        self._validate_prompt_tail_omission(req_msg, req_phase=req_phase, kv_handoff=kv_handoff)

    def _validate_prompt_tail_omission(
        self,
        req: pb.request_pb2.Request,
        *,
        req_phase: int,
        kv_handoff: pb.disagg_pb2.KvHandoff | None,
    ) -> None:
        if (
            req_phase != pb.common_pb2.PHASE_GENERATION_ONLY
            or not req.HasField("disagg")
            or req.disagg.prompt_tail_omitted_tokens <= 0
        ):
            return
        if (reason := prompt_tail_omission_blocker(req, kv_handoff)) is not None:
            _fail_validation(
                "disagg.prompt_tail_omitted_tokens",
                reason,
                pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            )

    def _validate_phase_and_disagg(
        self, req: pb.request_pb2.Request
    ) -> tuple[int, int, pb.disagg_pb2.KvHandoff | None]:
        c = pb.common_pb2
        err_ph, err_da = c.ERROR_CODE_PHASE_NOT_SUPPORTED, c.ERROR_CODE_UNSUPPORTED_IN_DISAGG
        req_phase = int(req.phase)
        if req_phase not in _VALID_PHASES:
            _fail_validation("phase", f"phase={req_phase} is not supported", err_ph)
        if req_phase == c.PHASE_AGGREGATED:
            if self.disagg_phases and c.PHASE_AGGREGATED not in self.disagg_phases:
                _fail_validation("phase", "phase=PHASE_AGGREGATED is not supported", err_ph)
            if req.HasField("disagg"):
                code = (
                    c.ERROR_CODE_INVALID_ARGUMENT
                    if self.supports_disagg
                    else c.ERROR_CODE_UNSUPPORTED
                )
                _fail_validation("disagg", "disagg must not be set on aggregated requests", code)
            return req_phase, c.SCHEDULE_STYLE_UNSPECIFIED, None

        if req_phase not in self.disagg_phases:
            _fail_validation("phase", f"phase={req_phase} is not supported", err_ph)
        if not self.disagg_transfer_backend:
            logger.error("Disaggregated request rejected: engine advertised empty transfer_backend")
            raise EngineRequestError(
                code=c.ERROR_CODE_DISAGG_UNAVAILABLE,
                message=error_code_to_public_message(c.ERROR_CODE_DISAGG_UNAVAILABLE),
                field="phase",
            )
        if not req.HasField("disagg"):
            _fail_validation("disagg", f"disagg is required for phase={req_phase}")

        disagg = req.disagg
        style = int(disagg.schedule_style)
        if style != c.SCHEDULE_STYLE_UNSPECIFIED and style not in self.disagg_schedule_styles:
            _fail_validation("disagg.schedule_style", f"unsupported style={style}", err_da)
        if req_phase == c.PHASE_CONTEXT_ONLY:
            if not self._caps.disagg.ctx_forces_single_token:
                _fail_validation(
                    "phase",
                    "context engine must advertise ctx_forces_single_token=true",
                    err_da,
                )
            if disagg.HasField("handoff"):
                _fail_validation("disagg.handoff", "handoff forbidden on CONTEXT_ONLY")
            if disagg.prompt_tail_omitted_tokens > 0:
                _fail_validation("disagg.prompt_tail_omitted_tokens", "only valid on GEN_ONLY")
            if style == c.SCHEDULE_STYLE_UNSPECIFIED:
                _fail_validation("disagg.schedule_style", "schedule_style required on CONTEXT_ONLY")
            if style == c.SCHEDULE_STYLE_GENERATION_FIRST and not disagg.HasField("request_id"):
                _fail_validation("disagg.request_id", "request_id required for GENERATION_FIRST")
            return req_phase, style, None

        if not disagg.HasField("handoff"):
            if not self._caps.disagg.benchmark_gen_only:
                _fail_validation("disagg.handoff", "handoff required", c.ERROR_CODE_HANDOFF_INVALID)
            return req_phase, style, None
        handoff = disagg.handoff
        if not handoff.handoff_bytes:
            _fail_validation("disagg.handoff", "empty handoff_bytes", c.ERROR_CODE_HANDOFF_INVALID)
        if (max_hb := self.disagg_max_handoff_bytes) > 0 and handoff.ByteSize() > max_hb:
            _fail_validation("disagg.handoff", f"handoff > max_handoff_bytes={max_hb}", err_da)
        # Verify the outer SignedHandoff envelope against the explicit request style BEFORE
        # parsing untrusted handoff_bytes; omitted style is never treated as GENERATION_FIRST.
        self._validate_mac_and_key_id(
            handoff.mac,
            handoff.key_id,
            require_unsigned=(style == c.SCHEDULE_STYLE_GENERATION_FIRST),
        )
        kv = pb.disagg_pb2.KvHandoff()
        try:
            kv.ParseFromString(handoff.handoff_bytes)
        except DecodeError:
            _fail_validation(
                "disagg.handoff", "malformed KvHandoff bytes", c.ERROR_CODE_HANDOFF_INVALID
            )
        if not disagg.HasField("request_id") or disagg.request_id != kv.disagg_request_id:
            _fail_validation(
                "disagg.request_id",
                "generation request_id must match handoff.disagg_request_id",
                c.ERROR_CODE_HANDOFF_INVALID,
            )
        kv_style = int(kv.schedule_style)
        expected_style = (
            c.SCHEDULE_STYLE_GENERATION_FIRST
            if style == c.SCHEDULE_STYLE_GENERATION_FIRST
            else c.SCHEDULE_STYLE_CONTEXT_FIRST
        )
        if kv_style != expected_style:
            err_field = (
                "disagg.schedule_style"
                if style != c.SCHEDULE_STYLE_UNSPECIFIED
                else "disagg.handoff"
            )
            _fail_validation(
                err_field,
                "schedule_style mismatches handoff",
                c.ERROR_CODE_HANDOFF_INVALID,
            )
        if kv_style not in self.disagg_schedule_styles:
            _fail_validation("disagg.schedule_style", f"unsupported style={kv_style}", err_da)
        if kv_style == c.SCHEDULE_STYLE_GENERATION_FIRST:
            if not kv.HasField("rendezvous_ticket"):
                _fail_validation(
                    "disagg.handoff",
                    "generation-first handoff requires rendezvous_ticket",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            if {f.name for f, _ in kv.ListFields()} - _GEN_FIRST_HANDOFF_FIELDS:
                _fail_validation(
                    "disagg.handoff",
                    "generation-first handoff contains non-subset fields",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            ticket = kv.rendezvous_ticket
            if not ticket.ctx_instance_id.strip() or kv.ctx_instance_id != ticket.ctx_instance_id:
                _fail_validation(
                    "disagg.handoff",
                    "generation-first ctx_instance_id conflicts with rendezvous_ticket",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            if (
                not ticket.transfer_backend.strip()
                or kv.transfer_backend != ticket.transfer_backend
                or ticket.transfer_backend != self.disagg_transfer_backend
            ):
                _fail_validation(
                    "disagg.handoff",
                    "generation-first transfer_backend conflicts with rendezvous_ticket or engine",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            if not ticket.endpoint.strip() or kv.ctx_endpoint != ticket.endpoint:
                _fail_validation(
                    "disagg.handoff",
                    "generation-first ctx_endpoint conflicts with rendezvous_ticket",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            if kv.HasField("ctx_dp_rank") != ticket.HasField("attention_dp_rank") or (
                kv.HasField("ctx_dp_rank") and int(kv.ctx_dp_rank) != int(ticket.attention_dp_rank)
            ):
                _fail_validation(
                    "disagg.handoff",
                    "generation-first ctx_dp_rank conflicts with rendezvous_ticket",
                    c.ERROR_CODE_HANDOFF_INVALID,
                )
            self._validate_mac_and_key_id(ticket.mac, ticket.key_id)
        return req_phase, kv_style, kv

    def _validate_mac_and_key_id(
        self, mac: bytes, key_id: str, *, require_unsigned: bool = False
    ) -> None:
        c, cap_pb = pb.common_pb2, pb.capabilities_pb2
        err_ho = c.ERROR_CODE_HANDOFF_INVALID
        scheme = int(self._caps.disagg.integrity.scheme) if self._caps.HasField("disagg") else 0
        if scheme not in _VALID_INTEGRITY_SCHEMES:
            _fail_validation("disagg.handoff", "unsupported handoff integrity scheme", err_ho)
        if require_unsigned or scheme == cap_pb.INTEGRITY_SCHEME_NONE:
            if mac or key_id:
                _fail_validation("disagg.handoff", "handoff mac and key_id must be empty", err_ho)
            return
        if len(mac) != 32 or not key_id.strip():
            _fail_validation("disagg.handoff", "handoff needs 32B mac and key_id", err_ho)
        if raw_keys := self._caps.disagg.integrity.key_ids:
            valid_keys = {str(k) for k in raw_keys if str(k).strip()}
            if key_id not in valid_keys:
                _fail_validation("disagg.handoff", "handoff key_id is not accepted", err_ho)

    def _validate_sampling(
        self, req: ProtoMessage, *, req_phase: int = pb.common_pb2.PHASE_AGGREGATED
    ) -> None:
        if not req.HasField("sampling"):
            return
        caps = self._caps
        sc = caps.sampling if caps.HasField("sampling") else None
        sp = req.sampling

        num_seq = int(sp.num_sequences) if sp.num_sequences else 1
        beam_w = int(sp.beam_width) if sp.beam_width else 1
        use_beam_search = bool(sp.use_beam_search) if sp.HasField("use_beam_search") else False
        err_da = pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
        is_phased = req_phase != pb.common_pb2.PHASE_AGGREGATED
        if is_phased:
            d_beam = max(1, int(caps.disagg.max_beam_width)) if caps.HasField("disagg") else 1
            if beam_w > d_beam:
                _fail_validation("sampling.beam_width", f"beam_width={beam_w} > {d_beam}", err_da)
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

        if is_phased and num_seq > 1:
            _fail_validation("sampling.num_sequences", f"n={num_seq} > disagg 1", err_da)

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

    def _validate_scheduling(
        self,
        req: pb.request_pb2.Request,
        *,
        req_phase: int = pb.common_pb2.PHASE_AGGREGATED,
        disagg_style: int = pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED,
    ) -> None:
        caps = self._caps
        sc = caps.sched if caps.HasField("sched") else None
        if req.HasField("queue_age_us"):
            c = pb.common_pb2
            if sc is None or not sc.queue_age:
                _fail_validation("queue_age_us", "unsupported", c.ERROR_CODE_UNSUPPORTED)
            eff_style = (
                disagg_style
                if disagg_style != c.SCHEDULE_STYLE_UNSPECIFIED
                else (int(req.disagg.schedule_style) if req.HasField("disagg") else 0)
            )
            if (
                req_phase == c.PHASE_GENERATION_ONLY
                and eff_style == c.SCHEDULE_STYLE_GENERATION_FIRST
            ):
                _fail_validation("queue_age_us", "forbidden on GENERATION_ONLY + GENERATION_FIRST")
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
            if req_phase != pb.common_pb2.PHASE_AGGREGATED:
                if req_phase != pb.common_pb2.PHASE_CONTEXT_ONLY:
                    _fail_validation(
                        "sched.subagent_affinity_id",
                        "sched.subagent_affinity_id is only supported on PHASE_CONTEXT_ONLY "
                        "in disaggregated mode",
                        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                    )
                if not sched.subagent_affinity_id.strip():
                    _fail_validation(
                        "sched.subagent_affinity_id",
                        "sched.subagent_affinity_id must be non-empty",
                    )
                if not (sched.HasField("conversation_id") and sched.conversation_id.strip()):
                    _fail_validation(
                        "sched.conversation_id",
                        "sched.subagent_affinity_id requires non-empty sched.conversation_id "
                        "in disaggregated mode",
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


def _unwrap_caps(caps: CapabilityCache | ProtoMessage) -> pb.capabilities_pb2.Capabilities:
    if isinstance(caps, CapabilityCache):
        return caps.capabilities
    return cast("pb.capabilities_pb2.Capabilities", caps)


def _disagg_view(
    caps: pb.capabilities_pb2.Capabilities,
) -> tuple[frozenset[int], str, frozenset[int], int, pb.capabilities_pb2.DisaggCapabilities | None]:
    agg = frozenset((pb.common_pb2.PHASE_AGGREGATED,))
    if not caps.HasField("disagg"):
        return agg, "", frozenset(), 0, None
    d = caps.disagg
    ph = frozenset(int(p) for p in d.phases) if d.phases else agg
    st = frozenset(int(s) for s in d.schedule_styles if int(s) in _VALID_SCHEDULE_STYLES)
    return ph, str(d.transfer_backend).strip(), st, int(d.max_handoff_bytes), d


def _parse_integrity(
    d: pb.capabilities_pb2.DisaggCapabilities | None,
) -> tuple[int, list[str], str | None]:
    cap_pb = pb.capabilities_pb2
    scheme = int(d.integrity.scheme) if d is not None else int(cap_pb.INTEGRITY_SCHEME_NONE)
    if scheme not in _VALID_INTEGRITY_SCHEMES:
        return scheme, [], f"disagg.integrity.scheme unsupported ({scheme})"
    if scheme == cap_pb.INTEGRITY_SCHEME_NONE:
        return scheme, [], None
    raw_keys = [str(k) for k in d.integrity.key_ids] if d is not None else []
    if not raw_keys or any(not k.strip() for k in raw_keys):
        return scheme, [], "disagg.integrity.key_ids missing or contains blank key_id"
    return scheme, raw_keys, None


def _parse_digest_versions(
    d: pb.capabilities_pb2.DisaggCapabilities | None,
) -> tuple[frozenset[int], str | None]:
    if d is None or not d.digest_versions:
        return frozenset(), None
    raw = [int(v) for v in d.digest_versions]
    if any(not (1 <= v <= 65535) for v in raw):
        return frozenset(), "disagg.digest_versions contains out-of-range value"
    return frozenset(raw), None


def _tok(c: pb.capabilities_pb2.Capabilities) -> tuple[int, tuple[int, ...], int | None, bytes]:
    if not c.HasField("tokenizer"):
        return (0, (), None, b"")
    t = c.tokenizer
    eos = tuple(sorted({int(x) for x in t.eos_token_ids}))
    bos = int(t.bos_token_id) if t.HasField("bos_token_id") else None
    return (int(t.vocab_size), eos, bos, bytes(t.files_sha256))


def _check_shared_caps(
    a: pb.capabilities_pb2.Capabilities,
    b: pb.capabilities_pb2.Capabilities,
    *,
    strict_files_sha256: bool,
    key_mode: Literal["signing", "overlap", "preserve_all"],
    require_kv_layout: bool = False,
    check_digest_overlap: bool = True,
) -> list[str]:
    err: list[str] = []
    am = a.model if a.HasField("model") else None
    bm = b.model if b.HasField("model") else None
    if (am is None) != (bm is None):
        err.append("model presence mismatch")
    elif am is not None and bm is not None:
        for attr in ("name", "architecture", "vocab_size", "is_encoder_decoder"):
            if getattr(am, attr) != getattr(bm, attr):
                err.append(f"model.{attr} mismatch")
        a_msl, b_msl = int(am.max_seq_len), int(bm.max_seq_len)
        if (a_msl == 0) != (b_msl == 0) or (a_msl > 0 and b_msl < a_msl):
            err.append(f"model.max_seq_len ({b_msl} vs {a_msl})")

    for name, av, bv in zip(("vocab_size", "eos", "bos", "files_sha256"), _tok(a), _tok(b)):
        if name == "files_sha256" and not strict_files_sha256:
            if av and bv and av != bv:
                err.append("tokenizer.files_sha256 mismatch")
        elif av != bv:
            err.append(f"tokenizer.{name} mismatch")

    a_tpb = int(a.kv.tokens_per_block) if a.HasField("kv") else 0
    b_tpb = int(b.kv.tokens_per_block) if b.HasField("kv") else 0
    if a_tpb != b_tpb:
        err.append(f"kv.tokens_per_block ({a_tpb} != {b_tpb})")

    ad = a.disagg if a.HasField("disagg") else None
    bd = b.disagg if b.HasField("disagg") else None
    al = (int(ad.kv_layout.dtype), bytes(ad.kv_layout.layout_fingerprint)) if ad else (0, b"")
    bl = (int(bd.kv_layout.dtype), bytes(bd.kv_layout.layout_fingerprint)) if bd else (0, b"")
    if require_kv_layout and (not al[1] or not bl[1]):
        err.append("disagg.kv_layout.layout_fingerprint missing")
    elif al != bl:
        err.append("disagg.kv_layout mismatch")

    a_sch, ak, a_int_err = _parse_integrity(ad)
    b_sch, bk, b_int_err = _parse_integrity(bd)
    err.extend(m for m in (a_int_err, b_int_err) if m is not None)
    if a_sch != b_sch:
        err.append(f"disagg.integrity.scheme ({a_sch} != {b_sch})")
    elif a_sch == pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256 and not (a_int_err or b_int_err):
        if key_mode == "signing":
            keys_ok = ak[0] in bk
        elif key_mode == "preserve_all":
            keys_ok = set(ak) <= set(bk)
        else:
            keys_ok = bool(set(ak) & set(bk))
        if not keys_ok:
            err.append("disagg.integrity.key_ids incompatible")

    # Request digests are optional: both peers omitting digest_versions is allowed,
    # while any declared version must be a valid u16 in [1, 65535] and peers must overlap
    # when context-first digest compatibility applies.
    a_dig, a_dig_err = _parse_digest_versions(ad)
    b_dig, b_dig_err = _parse_digest_versions(bd)
    err.extend(m for m in (a_dig_err, b_dig_err) if m is not None)
    if (
        check_digest_overlap
        and not (a_dig_err or b_dig_err)
        and (a_dig or b_dig)
        and not (a_dig & b_dig)
    ):
        err.append("disagg.digest_versions disjoint")
    if bool(ad and ad.uses_engine_state) != bool(bd and bd.uses_engine_state):
        err.append("disagg.uses_engine_state mismatch")
    return err


def _fail_peer_startup(prefix: str, err: list[str]) -> NoReturn:
    logger.error("%s: %s", prefix, "; ".join(err))
    raise EngineStartupError(
        error_code_to_public_message(pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE), fatal=True
    )


def validate_server_role(caps: CapabilityCache | ProtoMessage, expected_role: str) -> None:
    """Validate that ``caps`` satisfies the expected frontend ``--server_role``."""
    if not isinstance(expected_role, str):
        _fail_validation(None, f"expected_role must be str, got {type(expected_role).__name__}")
    role_key = expected_role.strip().lower()
    req_phase = _ROLE_TO_REQUIRED_PHASE.get(role_key)
    if req_phase is None:
        _fail_validation(None, f"Unsupported expected_role {expected_role!r}")
    phases, tb, styles, _, d = _disagg_view(_unwrap_caps(caps))
    err: list[str] = []
    if req_phase not in phases:
        err.append(f"phases {sorted(phases)} mismatch role={role_key!r}")
    if req_phase != pb.common_pb2.PHASE_AGGREGATED:
        if not tb:
            err.append(f"role={role_key!r} requires non-empty transfer_backend")
        if not (d and d.instance_id.strip()):
            err.append(f"role={role_key!r} requires non-empty disagg.instance_id")
        if not styles:
            err.append(f"role={role_key!r} requires non-empty disagg.schedule_styles")
        if not (d and d.kv_layout.layout_fingerprint):
            err.append(f"role={role_key!r} requires non-empty kv_layout.layout_fingerprint")
    if req_phase == pb.common_pb2.PHASE_CONTEXT_ONLY and not (d and d.ctx_forces_single_token):
        err.append("role='context' requires ctx_forces_single_token=true")
    if (int_err := _parse_integrity(d)[2]) is not None:
        err.append(int_err)
    if (dig_err := _parse_digest_versions(d)[1]) is not None:
        err.append(dig_err)
    if err:
        _fail_peer_startup(f"Server role mismatch (role={role_key!r})", err)


def prompt_tail_omission_blocker(
    req: pb.request_pb2.Request,
    kv_handoff: pb.disagg_pb2.KvHandoff | None,
) -> str | None:
    """Return an incompatibility reason when ``prompt_tail_omitted_tokens > 0`` is disallowed."""
    c = pb.common_pb2
    if kv_handoff is not None and (
        kv_handoff.HasField("remote_tail_start")
        or int(kv_handoff.schedule_style) == c.SCHEDULE_STYLE_GENERATION_FIRST
        or bool(kv_handoff.request_digest)
        or int(kv_handoff.digest_version) != 0
    ):
        return (
            "prompt_tail_omitted_tokens is incompatible with remote_tail_start, "
            "GENERATION_FIRST, or request_digest handoffs"
        )
    if req.HasField("sampling"):
        sp = req.sampling
        if (
            (sp.HasField("repetition_penalty") and sp.repetition_penalty != 1.0)
            or (sp.HasField("presence_penalty") and sp.presence_penalty != 0.0)
            or (sp.HasField("frequency_penalty") and sp.frequency_penalty != 0.0)
            or (sp.HasField("no_repeat_ngram_size") and sp.no_repeat_ngram_size > 0)
            or (sp.HasField("prompt_ignore_length") and sp.prompt_ignore_length > 0)
        ):
            return "prompt_tail_omitted_tokens is incompatible with prompt-dependent penalties"
    if req.HasField("output") and req.output.HasField("prompt_logprobs"):
        return "prompt_tail_omitted_tokens is incompatible with output.prompt_logprobs"
    if req.HasField("mm") and req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE:
        return "prompt_tail_omitted_tokens is incompatible with multimodal inputs"
    if (
        req.encoder_input_tokens
        or req.logits_processors
        or (req.HasField("stop") and bool(req.stop.bad_sequences))
    ):
        return (
            "prompt_tail_omitted_tokens is incompatible with encoder inputs, "
            "logits_processors, or bad_sequences"
        )
    return None


def validate_disagg_integrity(caps: CapabilityCache | ProtoMessage) -> None:
    """Raise ``EngineStartupError(fatal=True)`` on invalid disagg integrity or digest metadata."""
    _, _, _, _, d = _disagg_view(_unwrap_caps(caps))
    err: list[str] = []
    if (int_err := _parse_integrity(d)[2]) is not None:
        err.append(int_err)
    if (dig_err := _parse_digest_versions(d)[1]) is not None:
        err.append(dig_err)
    if err:
        _fail_peer_startup("Invalid disaggregated capabilities", err)


def validate_reconnect_compatibility(
    prev_caps: CapabilityCache | ProtoMessage,
    new_caps: CapabilityCache | ProtoMessage,
    *,
    expected_role: str | None = None,
) -> None:
    """Raise ``EngineStartupError(fatal=True)`` on incompatible capability drift."""
    prev, new = _unwrap_caps(prev_caps), _unwrap_caps(new_caps)
    if expected_role is not None:
        validate_server_role(new, expected_role)
    p_ph, p_tb, p_st, p_max, p_d = _disagg_view(prev)
    n_ph, n_tb, n_st, n_max, n_d = _disagg_view(new)
    is_phased = bool((p_ph | n_ph) - {pb.common_pb2.PHASE_AGGREGATED})
    key_mode: Literal["overlap", "preserve_all"] = (
        "preserve_all" if pb.common_pb2.PHASE_GENERATION_ONLY in p_ph else "overlap"
    )
    err = _check_shared_caps(
        prev,
        new,
        strict_files_sha256=True,
        key_mode=key_mode,
        require_kv_layout=is_phased,
    )
    if p_ph != n_ph:
        err.append("disagg.phases drifted")
    if p_tb != n_tb:
        err.append(f"disagg.transfer_backend ({p_tb!r} -> {n_tb!r})")
    if pb.common_pb2.PHASE_CONTEXT_ONLY in (p_ph | n_ph) and not (
        n_d and n_d.ctx_forces_single_token
    ):
        err.append("disagg.ctx_forces_single_token missing on reconnect")
    if p_d is not None or n_d is not None:
        if p_st and not (p_st <= n_st):
            err.append("disagg.schedule_styles lost")
        if n_max > 0 and (p_max == 0 or n_max < p_max):
            err.append(f"disagg.max_handoff_bytes tightened ({p_max} -> {n_max})")
        if not bool(p_d and p_d.benchmark_gen_only) and bool(n_d and n_d.benchmark_gen_only):
            err.append("disagg.benchmark_gen_only enabled on reconnect")
        if bool(p_d and p_d.supports_release) and not bool(n_d and n_d.supports_release):
            err.append("disagg.supports_release lost on reconnect")
    if err:
        _fail_peer_startup("Incompatible capabilities after reconnect", err)


def validate_pd_peer_pair(
    p_caps: CapabilityCache | ProtoMessage,
    d_caps: CapabilityCache | ProtoMessage,
) -> None:
    """Validate that P (context) and D (generation) peers advertise compatible capabilities."""
    p, d = _unwrap_caps(p_caps), _unwrap_caps(d_caps)
    p_ph, p_tb, p_st, p_max, p_d = _disagg_view(p)
    d_ph, d_tb, d_st, d_max, _ = _disagg_view(d)
    err: list[str] = []
    if pb.common_pb2.PHASE_CONTEXT_ONLY not in p_ph:
        err.append("P peer missing PHASE_CONTEXT_ONLY")
    if not (p_d and p_d.ctx_forces_single_token):
        err.append("P peer missing ctx_forces_single_token")
    if pb.common_pb2.PHASE_GENERATION_ONLY not in d_ph:
        err.append("D peer missing PHASE_GENERATION_ONLY")
    if not p_tb or not d_tb or p_tb != d_tb:
        err.append(f"disagg.transfer_backend (P={p_tb!r} vs D={d_tb!r})")
    shared_styles = p_st & d_st
    if not shared_styles:
        err.append("disagg.schedule_styles disjoint or empty")
    err.extend(
        _check_shared_caps(
            p,
            d,
            strict_files_sha256=False,
            key_mode="signing",
            require_kv_layout=True,
            check_digest_overlap=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST in shared_styles,
        )
    )
    if d_max > 0 and (p_max == 0 or d_max < p_max):
        err.append(f"disagg.max_handoff_bytes (D={d_max} < P={p_max})")
    if err:
        logger.error("Incompatible P/D peers: %s", "; ".join(err))
        code = pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE
        raise EngineRequestError(code=code, message=error_code_to_public_message(code))
