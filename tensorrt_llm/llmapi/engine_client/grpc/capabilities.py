# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAP-01..21 capability cache, ParamDomain validation, tokenizer fingerprint, and LoRA tracking."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlparse

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

from .errors import EngineStartupError

__all__ = [
    "CapabilityCache",
    "ClientCapabilities",
    "FINGERPRINT_FILES",
    "FingerprintMismatch",
    "LocalTokenizerFingerprint",
    "check_param_domain",
    "compare_tokenizer_fingerprint",
    "compute_local_tokenizer_fingerprint",
    "describe_param_domain",
    "validate_http_media_url",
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
) -> LocalTokenizerFingerprint:
    """Compute canonical CAP-02 tokenizer fingerprint from tokenizer, tokenizer_dir, and model_dir."""
    hf_tokenizer = getattr(tokenizer, "tokenizer", None)
    if hf_tokenizer is None:
        hf_tokenizer = tokenizer
    try:
        vocab_size = len(hf_tokenizer)  # type: ignore[arg-type]
    except TypeError:
        vocab_size = int(getattr(hf_tokenizer, "vocab_size", 0) or 0)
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
    if engine_proto.files_sha256 and local.files_sha256:
        if bytes(local.files_sha256) != bytes(engine_proto.files_sha256):
            mismatches.append(
                FingerprintMismatch(
                    "files_sha256",
                    local.files_sha256.hex(),
                    bytes(engine_proto.files_sha256).hex(),
                )
            )
    return mismatches


# ============================================================================
# ParamDomain checking
# ============================================================================


def _float_equal(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7)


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
    """Validate `value` against a *ParamDomain proto message; raise ValueError on mismatch."""
    if isinstance(value, bool) or (is_float and not math.isfinite(float(value))):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    if domain is None:
        raise ValueError(f"{field_name}={value!r} is not supported by this engine")
    kind = int(domain.kind)
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
        raise ValueError(f"{field_name}={value!r} is not supported by this engine")
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY:
        return
    if kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value"):
            lo = domain.min_value
            if getattr(domain, "min_exclusive", False):
                if not (value > lo):
                    raise ValueError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}"
                    )
            else:
                if not (value >= lo):
                    raise ValueError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}"
                    )
        if domain.HasField("max_value"):
            hi = domain.max_value
            if getattr(domain, "max_exclusive", False):
                if not (value < hi):
                    raise ValueError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}"
                    )
            else:
                if not (value <= hi):
                    raise ValueError(
                        f"{field_name}={value!r} is outside engine domain {describe_param_domain(domain)}"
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
            raise ValueError(
                f"{field_name}={value!r} is not accepted by this engine (allowed: {allowed})"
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
            raise ValueError(
                f"{field_name}={value!r} is not supported by this engine "
                f"(only no-effect value {allowed} is accepted)"
            )
        return
    raise ValueError(f"{field_name} has unknown engine ParamDomainKind={kind}")


def _has_control_or_whitespace(text: str) -> bool:
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in text)


def validate_http_media_url(raw_url: str, *, field_label: str = "media URL") -> None:
    """Strictly validate an http(s) media URL, rejecting control chars, whitespace, and port 0."""
    if not raw_url:
        raise ValueError(f"{field_label} must be a non-empty http/https URL")
    if _has_control_or_whitespace(raw_url):
        raise ValueError(f"{field_label} must not contain control characters or whitespace")
    try:
        parsed_url = urlparse(raw_url)
        port = parsed_url.port
    except ValueError as exc:
        raise ValueError(f"{field_label} is malformed: {exc}") from exc
    scheme = parsed_url.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"{field_label} only permits http/https schemes (got {scheme!r})")
    if not parsed_url.hostname:
        raise ValueError(f"{field_label} must include a non-empty hostname")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{field_label} port {port} must be in [1, 65535]")


def _effective_beam_width(sp: ProtoMessage) -> int:
    raw_beam_w = int(sp.beam_width) if sp.beam_width else 1
    if sp.beam_width_array:
        arr_max = max(int(a) for a in sp.beam_width_array)
        if arr_max > raw_beam_w:
            return arr_max
    return raw_beam_w


# Map TypedValue oneof branch -> TypedValueKind enum
_TYPED_VALUE_BRANCH_TO_KIND: dict[str, int] = {
    "bool_value": pb.common_pb2.TYPED_VALUE_KIND_BOOL,
    "i64_value": pb.common_pb2.TYPED_VALUE_KIND_I64,
    "f64_value": pb.common_pb2.TYPED_VALUE_KIND_F64,
    "string_value": pb.common_pb2.TYPED_VALUE_KIND_STRING,
    "bytes_value": pb.common_pb2.TYPED_VALUE_KIND_BYTES,
    "i64_list": pb.common_pb2.TYPED_VALUE_KIND_I64_LIST,
    "f64_list": pb.common_pb2.TYPED_VALUE_KIND_F64_LIST,
    "json": pb.common_pb2.TYPED_VALUE_KIND_JSON,
}

_GUIDED_ONEOF_TO_CAP_KIND: dict[str, int] = {
    "json_schema": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
    "json_object": pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
    "regex": pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
    "ebnf_grammar": pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
    "structural_tag": pb.capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
    "choice": pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
}

_MEDIA_SOURCE_ONEOF_TO_CAP_KIND: dict[str, int] = {
    "url": pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL,
    "data": pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA,
    "blob": pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB,
}

_MODEL_INPUT_ONEOF_TO_CAP_KIND: dict[str, int] = {
    "tensor": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR,
    "i64_list": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64_LIST,
    "f64_list": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64_LIST,
    "bool_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BOOL,
    "i64_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64,
    "f64_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64,
    "string_value": pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_STRING,
}

_ADMIN_COMMAND_CAP_FIELDS: dict[str, str] = {
    "start_profile": "profile",
    "stop_profile": "profile",
    "sleep": "sleep_wakeup",
    "wakeup": "sleep_wakeup",
    "update_weights": "update_weights",
    "reset_prefix_cache": "reset_prefix_cache",
    "truncate_kv": "truncate_kv",
    "get_memory_status": "memory_status",
    "get_memory_report": "memory_report",
}


class CapabilityCache:
    """Caches CAP-01..21 Capabilities snapshot, validates Requests pre-submit, and tracks LoRAs."""

    def __init__(self, capabilities: ProtoMessage | None = None) -> None:
        self._caps: ProtoMessage = (
            capabilities if capabilities is not None else pb.capabilities_pb2.Capabilities()
        )
        self._loras_by_id: dict[int, ProtoMessage] = {}
        self._loras_by_name: dict[str, ProtoMessage] = {}
        self._ext_registry: dict[str, dict[str, int]] = {}
        self._model_input_specs: dict[str, ProtoMessage] = {}
        self._additional_context_names: set[str] = set()
        self._additional_generation_names: set[str] = set()
        self._rebuild_indices()

    @property
    def capabilities(self) -> ProtoMessage:
        return self._caps

    @property
    def model(self) -> ProtoMessage:
        return self._caps.model

    @property
    def engine_name(self) -> str:
        return self._caps.model.engine_name or "trtllm-engine"

    @property
    def loaded_loras(self) -> dict[int, ProtoMessage]:
        return dict(self._loras_by_id)

    @property
    def supports_memory_report(self) -> bool:
        """Return True when the engine declares Capabilities.admin.memory_report."""
        return bool(self._caps.HasField("admin") and self._caps.admin.memory_report)

    def supports_admin(self, command: str) -> bool:
        """Return True when the given AdminRequest command (or admin cap field) is declared."""
        if not self._caps.HasField("admin"):
            return False
        cap_field = _ADMIN_COMMAND_CAP_FIELDS.get(command, command)
        return bool(getattr(self._caps.admin, cap_field, False))

    def extension_keys(self, namespace: str) -> dict[str, int]:
        """Return registered extension keys -> TypedValueKind for ``namespace`` (CAP-20)."""
        return dict(self._ext_registry.get(namespace, {}))

    def model_input_spec(self, path: str) -> ProtoMessage | None:
        """Return registered ModelInputSpec for ``path``, if declared in CAP-12."""
        return self._model_input_specs.get(path)

    def update(self, capabilities: ProtoMessage) -> None:
        """Replace cached CAP-01..21 snapshot (on handshake, GetInfo, or CAPABILITIES_CHANGED)."""
        self._caps = capabilities
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        caps = self._caps
        self._loras_by_id.clear()
        self._loras_by_name.clear()
        if caps.HasField("lora"):
            for info in caps.lora.loaded:
                self._loras_by_id[int(info.adapter_id)] = info
                if info.name:
                    self._loras_by_name[info.name] = info

        # CAP-20 ext.namespaces is the sole registry for "mm.io" and "mm.processor" keys.
        self._ext_registry.clear()
        if caps.HasField("ext"):
            for ns_spec in caps.ext.namespaces:
                self._ext_registry[ns_spec.ext_namespace] = {
                    k.key: int(k.kind) for k in ns_spec.keys
                }

        if caps.HasField("mm"):
            self._model_input_specs = {spec.path: spec for spec in caps.mm.model_input_names}
        else:
            self._model_input_specs = {}

        self._additional_context_names.clear()
        self._additional_generation_names.clear()
        if caps.HasField("outputs"):
            for spec in caps.outputs.additional_names:
                if spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT:
                    self._additional_context_names.add(spec.name)
                elif spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION:
                    self._additional_generation_names.add(spec.name)

    def sync_loras(self, adapters: Sequence[ProtoMessage]) -> None:
        """Replace cached LoRA set from ControlService.LoraList."""
        self._loras_by_id.clear()
        self._loras_by_name.clear()
        for info in adapters:
            self._loras_by_id[int(info.adapter_id)] = info
            if info.name:
                self._loras_by_name[info.name] = info

    def apply_lora_set_changed(self, delta: ProtoMessage) -> None:
        """Apply incremental LoraSetChanged notification."""
        for aid in delta.removed:
            old = self._loras_by_id.pop(int(aid), None)
            if old is not None and old.name:
                if self._loras_by_name.get(old.name) is old:
                    self._loras_by_name.pop(old.name, None)
        for info in delta.added:
            self._loras_by_id[int(info.adapter_id)] = info
            if info.name:
                self._loras_by_name[info.name] = info

    def check_tokenizer_fingerprint(
        self,
        tokenizer: object,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        tokenizer_dir: str | os.PathLike[str] | None = None,
        strict: bool = True,
    ) -> list[FingerprintMismatch]:
        """Verify local tokenizer against CAP-02 TokenizerFingerprint.

        Raises EngineStartupError if strict=True and mismatches are found.
        """
        if not self._caps.HasField("tokenizer"):
            return []
        eng_fp = self._caps.tokenizer
        if not eng_fp.vocab_size and not eng_fp.eos_token_ids and not eng_fp.files_sha256:
            return []
        try:
            local_fp = compute_local_tokenizer_fingerprint(
                tokenizer, model_dir, tokenizer_dir=tokenizer_dir
            )
        except (NotImplementedError, OSError, TypeError, ValueError) as exc:
            if strict:
                raise EngineStartupError(
                    f"Tokenizer fingerprint check failed: cannot fingerprint local tokenizer: {exc}"
                ) from exc
            return []
        mismatches = compare_tokenizer_fingerprint(local_fp, eng_fp)
        if mismatches and strict:
            detail = "; ".join(str(m) for m in mismatches)
            raise EngineStartupError(
                f"Tokenizer fingerprint mismatch with engine {self.engine_name!r}: {detail}"
            )
        return mismatches

    def validate_typed_extension(self, ext: ProtoMessage, expected_namespace: str) -> None:
        """Validate a TypedExtension against CAP-20 ext.namespaces and max_bytes."""
        if ext.ext_namespace != expected_namespace:
            raise ValueError(
                f"TypedExtension namespace must be {expected_namespace!r}, got {ext.ext_namespace!r}"
            )
        reg = self._ext_registry.get(expected_namespace)
        if reg is None:
            raise ValueError(
                f"Extension namespace {expected_namespace!r} is not registered by engine {self.engine_name!r}"
            )
        seen: set[str] = set()
        for entry in ext.entries:
            if entry.key in seen:
                raise ValueError(f"Duplicate extension key {expected_namespace}.{entry.key!r}")
            seen.add(entry.key)
            expected_kind = reg.get(entry.key)
            if expected_kind is None:
                raise ValueError(
                    f"Extension key {expected_namespace}.{entry.key!r} is not supported by engine {self.engine_name!r}"
                )
            branch = entry.value.WhichOneof("value")
            actual_kind = _TYPED_VALUE_BRANCH_TO_KIND.get(branch or "", 0)
            if actual_kind != expected_kind:
                raise ValueError(
                    f"Extension key {expected_namespace}.{entry.key!r} type mismatch: "
                    f"got branch {branch!r} (kind={actual_kind}), expected kind={expected_kind}"
                )

    def validate_request(self, req: ProtoMessage, *, max_request_bytes: int = 0) -> None:
        """Synchronous pre-submit capability and domain validation (raises ValueError -> HTTP 400)."""
        caps = self._caps

        if not req.HasField("handle"):
            raise ValueError("request.handle is required")

        if not req.prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")

        if max_request_bytes > 0:
            req_size = req.ByteSize()
            if req_size > max_request_bytes:
                raise ValueError(
                    f"Request serialized size {req_size} exceeds session limit max_request_bytes={max_request_bytes}"
                )

        # Prompt length & token-id range vs CAP-01/CAP-02 (pure text / preprocessed; media expands on engine)
        mm_mode = req.mm.mode if req.HasField("mm") else pb.request_pb2.MULTIMODAL_MODE_NONE
        phase = int(req.phase)
        parsed_handoff: ProtoMessage | None = None
        handoff_parse_exc: Exception | None = None
        handoff_parsed = False

        def _get_parsed_handoff() -> tuple[ProtoMessage | None, Exception | None]:
            nonlocal parsed_handoff, handoff_parse_exc, handoff_parsed
            if not handoff_parsed:
                handoff_parsed = True
                if (
                    req.HasField("disagg")
                    and req.disagg.HasField("handoff")
                    and req.disagg.handoff.handoff_bytes
                ):
                    max_ho_bytes = (
                        int(caps.disagg.max_handoff_bytes) if caps.HasField("disagg") else 0
                    )
                    if max_ho_bytes > 0 and req.disagg.handoff.ByteSize() > max_ho_bytes:
                        return None, None
                    ho = pb.disagg_pb2.KvHandoff()
                    try:
                        ho.ParseFromString(req.disagg.handoff.handoff_bytes)
                        parsed_handoff = ho
                    except (DecodeError, ValueError, TypeError) as exc:
                        handoff_parse_exc = exc
            return parsed_handoff, handoff_parse_exc

        if req.encoder_input_tokens:
            if not (caps.HasField("model") and caps.model.is_encoder_decoder):
                raise ValueError("encoder_input_tokens is only supported on encoder-decoder models")
        if caps.HasField("model"):
            vocab_limit = int(caps.model.vocab_size) if caps.model.vocab_size > 0 else 0
            if vocab_limit > 0:
                for tok in req.prompt_tokens:
                    if tok < 0 or tok >= vocab_limit:
                        raise ValueError(
                            f"prompt token id {tok} is out of vocab range [0, {vocab_limit})"
                        )
            cp_size = (
                max(1, int(caps.parallel.cp))
                if caps.HasField("parallel") and caps.parallel.cp
                else 1
            )
            eff_prompt = len(req.prompt_tokens) // cp_size
            if mm_mode != pb.request_pb2.MULTIMODAL_MODE_MEDIA:
                defer_gen_only_seq_len = False
                if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                    early_ho, _ = _get_parsed_handoff()
                    defer_gen_only_seq_len = (
                        early_ho is not None
                        and early_ho.HasField("expanded_prompt_tokens")
                        and bool(early_ho.expanded_prompt_tokens.tokens)
                    )
                if (
                    caps.model.max_seq_len > 0
                    and not defer_gen_only_seq_len
                    and eff_prompt >= caps.model.max_seq_len
                ):
                    raise ValueError(
                        f"This model's maximum context length is {caps.model.max_seq_len} tokens. "
                        f"However, your messages resulted in {len(req.prompt_tokens)} tokens."
                    )
                if (
                    phase != pb.common_pb2.PHASE_GENERATION_ONLY
                    and not caps.model.chunked_prefill
                    and caps.model.max_num_tokens > 0
                    and eff_prompt > caps.model.max_num_tokens
                ):
                    raise ValueError(
                        f"prompt length {len(req.prompt_tokens)} exceeds max_num_tokens "
                        f"{caps.model.max_num_tokens} without chunked_prefill"
                    )

        # Stop params (REQ-40..46 / CAP-05)
        if not req.HasField("stop") or not req.stop.HasField("end_id"):
            raise ValueError("stop.end_id is required")
        stop = req.stop
        if stop.HasField("max_tokens") and stop.max_tokens < 1:
            raise ValueError(f"stop.max_tokens must be >= 1, got {stop.max_tokens}")
        sc = caps.stop if caps.HasField("stop") else None
        if stop.HasField("min_tokens"):
            if sc is None or not sc.HasField("min_tokens"):
                raise ValueError("stop.min_tokens is not supported by this engine")
            check_param_domain("stop.min_tokens", stop.min_tokens, sc.min_tokens)
        if stop.sequences:
            max_seqs = int(sc.max_sequences) if sc is not None else 0
            if max_seqs == 0:
                raise ValueError("stop.sequences is not supported by this engine")
            if len(stop.sequences) > max_seqs:
                raise ValueError(
                    f"stop.sequences has {len(stop.sequences)} entries, max is {max_seqs}"
                )
            max_seq_len_stop = int(sc.max_sequence_len) if sc is not None else 0
            for i, seq in enumerate(stop.sequences):
                if not seq.tokens:
                    raise ValueError(f"stop.sequences[{i}] must be non-empty")
                if max_seq_len_stop > 0 and len(seq.tokens) > max_seq_len_stop:
                    raise ValueError(
                        f"stop.sequences[{i}] length {len(seq.tokens)} > max {max_seq_len_stop}"
                    )
        if stop.bad_sequences:
            if sc is None or not sc.bad_sequences:
                raise ValueError("stop.bad_sequences is not supported by this engine")
            max_bad = int(sc.max_bad_sequences or sc.max_sequences)
            if max_bad > 0 and len(stop.bad_sequences) > max_bad:
                raise ValueError(
                    f"stop.bad_sequences has {len(stop.bad_sequences)} entries, max is {max_bad}"
                )
            max_bad_len = int(sc.max_bad_sequence_len or sc.max_sequence_len)
            for i, seq in enumerate(stop.bad_sequences):
                if not seq.tokens:
                    raise ValueError(f"stop.bad_sequences[{i}] must be non-empty")
                if max_bad_len > 0 and len(seq.tokens) > max_bad_len:
                    raise ValueError(
                        f"stop.bad_sequences[{i}] length {len(seq.tokens)} > max {max_bad_len}"
                    )

        # Sampling & Beam (REQ-20..35 / CAP-03, CAP-04)
        self._validate_sampling_and_beam(req)

        # Output options (REQ-47..51, REQ-56 / CAP-06, CAP-07, CAP-08)
        self._validate_output_options(req)

        # Named logits_processors (REQ-53 / CAP-09; thinking_budget runs in client common layer)
        if req.logits_processors:
            registered = set(caps.proc.registered_names) if caps.HasField("proc") else set()
            for name in req.logits_processors:
                if name not in registered:
                    raise ValueError(
                        f"logits_processors entry {name!r} is not registered by engine {self.engine_name!r}"
                    )

        # Guided decoding (REQ-54 / CAP-10)
        if req.HasField("guided"):
            gkind = req.guided.WhichOneof("kind")
            if gkind is not None:
                cap_kind = _GUIDED_ONEOF_TO_CAP_KIND.get(gkind, 0)
                allowed_kinds = set(caps.guided.kinds) if caps.HasField("guided") else set()
                if cap_kind not in allowed_kinds:
                    raise ValueError(
                        f"guided_decoding guided.{gkind} is not supported by this engine"
                    )
                if gkind == "json_object" and not req.guided.json_object:
                    raise ValueError("guided.json_object must be true when set")

        # LoRA (REQ-55 / CAP-11)
        if req.HasField("lora"):
            self._validate_lora(req.lora)

        # Multimodal (REQ-10..17 / CAP-12, CAP-20)
        if req.HasField("mm") and req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE:
            self._validate_multimodal(req.mm)

        # Scheduling & queue_age (REQ-07, REQ-60..65 / CAP-13)
        self._validate_scheduling(req)

        # KV params (REQ-66..68 / CAP-14)
        self._validate_kv(req)

        # Disagg (REQ-05, REQ-70..73 / CAP-15)
        self._validate_disagg(
            req,
            parsed_handoff=parsed_handoff if handoff_parsed else None,
            handoff_parse_exc=handoff_parse_exc if handoff_parsed else None,
            handoff_already_parsed=handoff_parsed,
        )

    def _validate_sampling_and_beam(self, req: ProtoMessage) -> None:
        caps = self._caps
        sc = caps.sampling if caps.HasField("sampling") else None
        bc = caps.beam if caps.HasField("beam") else None
        if not req.HasField("sampling"):
            if bc is not None and int(bc.max_beam_width) > 1:
                check_param_domain(
                    "sampling.beam_width",
                    1,
                    bc.beam_width if bc.HasField("beam_width") else None,
                )
            return
        sp = req.sampling

        num_seq = int(sp.num_sequences) if sp.num_sequences else 1
        raw_beam_w = int(sp.beam_width) if sp.beam_width else 1
        use_beam_search = bool(sp.use_beam_search) if sp.HasField("use_beam_search") else False

        arr_max = 0
        if sp.beam_width_array:
            if bc is None or not bc.width_array:
                raise ValueError("sampling.beam_width_array is not supported by this engine")
            arr = [int(a) for a in sp.beam_width_array]
            if any(a == 0 for a in arr) or any(arr[i] > arr[i + 1] for i in range(len(arr) - 1)):
                raise ValueError("sampling.beam_width_array must be positive and non-decreasing")
            arr_max = max(arr)
            if arr_max > int(bc.max_beam_width):
                raise ValueError(
                    f"sampling.beam_width_array max {arr_max} exceeds engine max_beam_width="
                    f"{bc.max_beam_width}"
                )

        beam_w = max(raw_beam_w, arr_max) if arr_max > 0 else raw_beam_w
        is_beam = use_beam_search or beam_w > 1 or bool(sp.beam_width_array)

        if is_beam and num_seq > 1:
            raise ValueError("sampling.num_sequences must be 1 when beam search is enabled")

        max_num_seq = max(1, int(sc.max_num_sequences)) if sc is not None else 1
        if num_seq > max_num_seq:
            raise ValueError(
                f"sampling.num_sequences={num_seq} exceeds engine max_num_sequences={max_num_seq}"
            )

        if bc is not None:
            if use_beam_search and bc.max_beam_width <= 1:
                raise ValueError("sampling.use_beam_search is not supported by this engine")
            if beam_w > 1 and bc.max_beam_width <= 1:
                raise ValueError(f"sampling.beam_width={beam_w} is not supported by this engine")
            if beam_w > max(1, int(bc.max_beam_width)):
                raise ValueError(
                    f"sampling.beam_width={beam_w} exceeds engine max_beam_width={bc.max_beam_width}"
                )
            if sp.beam_width > 0 or bool(sp.beam_width_array) or int(bc.max_beam_width) > 1:
                check_param_domain(
                    "sampling.beam_width",
                    beam_w,
                    bc.beam_width if bc.HasField("beam_width") else None,
                )
            if sp.HasField("length_penalty"):
                check_param_domain(
                    "sampling.length_penalty",
                    sp.length_penalty,
                    bc.length_penalty if bc.HasField("length_penalty") else None,
                    is_float=True,
                )
            if sp.HasField("early_stopping"):
                check_param_domain(
                    "sampling.early_stopping",
                    sp.early_stopping,
                    bc.early_stopping if bc.HasField("early_stopping") else None,
                )
            if sp.HasField("beam_search_diversity_rate"):
                check_param_domain(
                    "sampling.beam_search_diversity_rate",
                    sp.beam_search_diversity_rate,
                    bc.diversity_rate if bc.HasField("diversity_rate") else None,
                    is_float=True,
                )
        else:
            if beam_w > 1 or use_beam_search:
                raise ValueError(f"sampling.beam_width={beam_w} is not supported by this engine")
            if sp.HasField("length_penalty"):
                raise ValueError("sampling.length_penalty is not supported by this engine")
            if sp.HasField("early_stopping"):
                raise ValueError("sampling.early_stopping is not supported by this engine")
            if sp.HasField("beam_search_diversity_rate"):
                raise ValueError(
                    "sampling.beam_search_diversity_rate is not supported by this engine"
                )

        if sp.HasField("num_return_beams") and (
            sp.num_return_beams == 0 or sp.num_return_beams > beam_w
        ):
            raise ValueError(
                f"sampling.num_return_beams ({sp.num_return_beams}) must be in [1, {beam_w}]"
            )

        float_fields = (
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_p_decay", "top_p_decay"),
            ("top_p_min", "top_p_min"),
            ("min_p", "min_p"),
            ("repetition_penalty", "repetition_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
        )
        for req_f, cap_f in float_fields:
            if sp.HasField(req_f):
                dom = getattr(sc, cap_f) if (sc is not None and sc.HasField(cap_f)) else None
                check_param_domain(f"sampling.{req_f}", getattr(sp, req_f), dom, is_float=True)

        int_fields = (
            ("top_k", "top_k"),
            ("top_p_reset_ids", "top_p_reset_ids"),
            ("seed", "seed"),
            ("prompt_ignore_length", "prompt_ignore_length"),
            ("no_repeat_ngram_size", "no_repeat_ngram_size"),
        )
        for req_f, cap_f in int_fields:
            if sp.HasField(req_f):
                dom = getattr(sc, cap_f) if (sc is not None and sc.HasField(cap_f)) else None
                check_param_domain(f"sampling.{req_f}", getattr(sp, req_f), dom, is_float=False)

        if sp.logit_bias:
            if sc is None or not (sc.HasField("logit_bias") and sc.logit_bias.supported):
                raise ValueError("sampling.logit_bias is not supported by this engine")
            if sc.logit_bias.max_entries > 0 and len(sp.logit_bias) > sc.logit_bias.max_entries:
                raise ValueError(
                    f"sampling.logit_bias has {len(sp.logit_bias)} entries, max is {sc.logit_bias.max_entries}"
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
                    raise ValueError(f"Duplicate token_id {tid} in sampling.logit_bias")
                seen_ids.add(tid)
                if tid < 0 or (vocab_limit > 0 and tid >= vocab_limit):
                    raise ValueError(
                        f"sampling.logit_bias token_id {tid} is outside [0, {vocab_limit})"
                    )
                if not math.isfinite(entry.bias) or not (-100.0 <= entry.bias <= 100.0):
                    raise ValueError(
                        f"sampling.logit_bias bias {entry.bias} must be finite in [-100, 100]"
                    )

        if sp.logprobs_mode != pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED:
            valid_modes = list(caps.logprobs.modes) if caps.HasField("logprobs") else []
            if int(sp.logprobs_mode) not in valid_modes:
                raise ValueError(
                    f"sampling.logprobs_mode={sp.logprobs_mode} is not supported by this engine"
                )

    def _validate_output_options(self, req: ProtoMessage) -> None:
        if not req.HasField("output"):
            return
        caps = self._caps
        out = req.output
        caps_lp = caps.logprobs if caps.HasField("logprobs") else None
        if out.HasField("logprobs"):
            if caps_lp is None or not caps_lp.HasField("max_top_k"):
                raise ValueError("output.logprobs is not supported by this engine")
            if out.logprobs > caps_lp.max_top_k:
                raise ValueError(
                    f"output.logprobs={out.logprobs} exceeds engine max_top_k={caps_lp.max_top_k}"
                )
        if out.HasField("logprob_rank") and out.logprob_rank:
            if caps_lp is None or not caps_lp.rank:
                raise ValueError("output.logprob_rank is not supported by this engine")
        if out.HasField("prompt_logprobs"):
            if caps_lp is None or not (caps_lp.HasField("prompt") and caps_lp.prompt.supported):
                raise ValueError("output.prompt_logprobs is not supported by this engine")
            if out.prompt_logprobs > caps_lp.prompt.max_top_k:
                raise ValueError(
                    f"output.prompt_logprobs={out.prompt_logprobs} exceeds engine max_top_k="
                    f"{caps_lp.prompt.max_top_k}"
                )
        if out.HasField("prompt_logprob_rank") and out.prompt_logprob_rank:
            if caps_lp is None or not caps_lp.rank:
                raise ValueError("output.prompt_logprob_rank is not supported by this engine")
        if out.HasField("tensors"):
            t = out.tensors
            oc = caps.outputs if caps.HasField("outputs") else None
            if t.context_logits and not (oc and oc.context_logits):
                raise ValueError(
                    "return_context_logits (output.tensors.context_logits) is not supported by this engine"
                )
            if t.generation_logits and not (oc and oc.generation_logits):
                raise ValueError(
                    "return_generation_logits (output.tensors.generation_logits) is not supported by this engine"
                )
            if t.encoder_output and not (oc and oc.encoder_output):
                raise ValueError("output.tensors.encoder_output is not supported by this engine")
            if t.routed_experts and not (oc and oc.routed_experts):
                raise ValueError("output.tensors.routed_experts is not supported by this engine")
            for name in t.additional_context:
                if name not in self._additional_context_names:
                    raise ValueError(
                        f"output.tensors.additional_context={name!r} is not supported by this engine"
                    )
            for name in t.additional_generation:
                if name not in self._additional_generation_names:
                    raise ValueError(
                        f"output.tensors.additional_generation={name!r} is not supported by this engine"
                    )
        if out.HasField("metrics"):
            m = out.metrics
            mc = caps.metrics if caps.HasField("metrics") else None
            if m.perf and not (mc and mc.perf):
                raise ValueError("output.metrics.perf is not supported by this engine")
            if m.time_breakdown and not (mc and mc.time_breakdown):
                raise ValueError("output.metrics.time_breakdown is not supported by this engine")
            if m.decoding_stats and not (mc and mc.decoding_stats):
                raise ValueError("output.metrics.decoding_stats is not supported by this engine")
        if out.return_expanded_prompt:
            mm_modes = set(caps.mm.modes) if caps.HasField("mm") else set()
            if pb.request_pb2.MULTIMODAL_MODE_MEDIA not in mm_modes:
                raise ValueError(
                    "output.return_expanded_prompt requires CAP-12 MULTIMODAL_MODE_MEDIA"
                )

    def _validate_lora(self, lora: ProtoMessage) -> None:
        caps = self._caps
        if not (caps.HasField("lora") and caps.lora.supported):
            raise ValueError("lora is not supported by this engine")
        lc = caps.lora
        if lora.format != pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
            if int(lora.format) not in list(lc.formats):
                raise ValueError(f"lora.format={lora.format} is not supported by this engine")
        existing = self._loras_by_id.get(int(lora.adapter_id))
        if lora.HasField("path"):
            if not lc.path_loading:
                raise ValueError("on-demand lora.path loading is not supported by this engine")
            if not lora.path:
                raise ValueError("lora.path must be non-empty when set")
            if "\x00" in lora.path:
                raise ValueError("lora.path must not contain NUL bytes")
            if existing is not None and existing.HasField("path") and existing.path:
                existing_norm = os.path.normpath(existing.path)
                req_norm = os.path.normpath(lora.path)
                if existing_norm != req_norm:
                    # Only raise a client-side conflict when both paths exist locally and resolve
                    # to distinct canonical paths via os.path.realpath(). For relative paths,
                    # remote paths absent on the client host, or engine-host-only symlinks,
                    # defer strict path-identity conflict detection to the engine's LoraRegistry.
                    if os.path.exists(lora.path) and os.path.exists(existing.path):
                        req_resolved = os.path.realpath(lora.path)
                        existing_resolved = os.path.realpath(existing.path)
                        if req_resolved != existing_resolved:
                            raise ValueError(
                                f"LoRA conflict for adapter_id={lora.adapter_id}: "
                                f"existing path={existing.path!r}, requested path={lora.path!r}"
                            )
        else:
            if existing is None:
                raise ValueError(
                    f"LoRA adapter_id={lora.adapter_id} is not loaded and no path was provided"
                )

    def _validate_multimodal(self, mm: ProtoMessage) -> None:
        caps = self._caps
        if not caps.HasField("mm") or not caps.mm.modes:
            raise ValueError("multimodal input is not supported by this engine")
        mc = caps.mm
        if mm.mode not in mc.modes:
            raise ValueError(f"mm.mode={mm.mode} is not supported by this engine")
        if mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
            if mm.model_inputs or mm.embeddings or mm.items or mm.HasField("item_metadata"):
                raise ValueError(
                    "mm.model_inputs, mm.embeddings, mm.items, and mm.item_metadata are not permitted in MEDIA mode"
                )
            if mc.max_items > 0 and len(mm.media) > mc.max_items:
                raise ValueError(f"mm.media has {len(mm.media)} items, max is {mc.max_items}")
            allowed_mod = set(mc.modalities)
            allowed_src = set(mc.media_sources)
            for idx, item in enumerate(mm.media):
                if item.modality not in allowed_mod:
                    raise ValueError(
                        f"mm.media[{idx}].modality={item.modality} is not supported by this engine"
                    )
                src = item.WhichOneof("source")
                src_kind = _MEDIA_SOURCE_ONEOF_TO_CAP_KIND.get(src or "", 0)
                if src_kind not in allowed_src:
                    raise ValueError(
                        f"mm.media[{idx}].source={src!r} is not supported by this engine"
                    )
                if src == "url":
                    validate_http_media_url(item.url, field_label=f"mm.media[{idx}].url")
        elif mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
            if mm.media:
                raise ValueError("mm.media is not permitted in PREPROCESSED mode")
            if mc.max_items > 0 and len(mm.items) > mc.max_items:
                raise ValueError(f"mm.items has {len(mm.items)} items, max is {mc.max_items}")
            if mc.item_metadata and not mm.HasField("item_metadata"):
                raise ValueError("mm.item_metadata is required in PREPROCESSED mode by this engine")
            if mm.embeddings and not mc.precomputed_embeddings:
                raise ValueError(
                    "mm.embeddings (precomputed embeddings) is not supported by this engine"
                )
            if self._model_input_specs:
                for mi in mm.model_inputs:
                    spec = self._model_input_specs.get(mi.path)
                    if spec is None:
                        raise ValueError(
                            f"mm.model_inputs path {mi.path!r} is not registered by this engine"
                        )
                    vkind = _MODEL_INPUT_ONEOF_TO_CAP_KIND.get(mi.WhichOneof("value") or "", 0)
                    if spec.kind != 0 and vkind != spec.kind:
                        raise ValueError(
                            f"mm.model_inputs[{mi.path!r}] value kind mismatch: got {vkind}, expected {spec.kind}"
                        )
                    if vkind == pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR:
                        if spec.dtype != 0 and mi.tensor.dtype != spec.dtype:
                            raise ValueError(
                                f"mm.model_inputs[{mi.path!r}] dtype mismatch: "
                                f"got {mi.tensor.dtype}, expected {spec.dtype}"
                            )
                        if spec.HasField("rank") and len(mi.tensor.shape) != spec.rank:
                            raise ValueError(
                                f"mm.model_inputs[{mi.path!r}] rank mismatch: "
                                f"got {len(mi.tensor.shape)}, expected {spec.rank}"
                            )
        ext_bytes = 0
        if mm.HasField("io_options"):
            self.validate_typed_extension(mm.io_options, "mm.io")
            ext_bytes += mm.io_options.ByteSize()
        if mm.HasField("processor_options"):
            self.validate_typed_extension(mm.processor_options, "mm.processor")
            ext_bytes += mm.processor_options.ByteSize()
        if caps.HasField("ext") and caps.ext.max_bytes > 0 and ext_bytes > caps.ext.max_bytes:
            raise ValueError(
                f"Total TypedExtension size {ext_bytes} exceeds CAP-20 max_bytes={caps.ext.max_bytes}"
            )

    def _validate_scheduling(self, req: ProtoMessage) -> None:
        caps = self._caps
        sc = caps.sched if caps.HasField("sched") else None
        if req.HasField("queue_age_us"):
            if sc is None or not sc.queue_age:
                raise ValueError("queue_age_us is not supported by this engine")
        if not req.HasField("sched"):
            return
        sched = req.sched
        if sched.HasField("priority"):
            if sc is None or not (sc.HasField("priority") and sc.priority.supported):
                raise ValueError("sched.priority is not supported by this engine")
            if not math.isfinite(sched.priority) or not (0.0 <= sched.priority <= 1.0):
                raise ValueError(f"sched.priority must be in [0, 1], got {sched.priority}")
        if sched.HasField("attention_dp_rank"):
            if sc is None or not sc.dp_targeting:
                raise ValueError("sched.attention_dp_rank is not supported by this engine")
            dp_size = (
                max(1, int(caps.parallel.attention_dp_size)) if caps.HasField("parallel") else 1
            )
            if int(sched.attention_dp_rank) >= dp_size:
                raise ValueError(
                    f"sched.attention_dp_rank={sched.attention_dp_rank} >= "
                    f"attention_dp_size={dp_size}"
                )
            num_sequences = (
                int(req.sampling.num_sequences)
                if (req.HasField("sampling") and req.sampling.num_sequences > 0)
                else 1
            )
            if num_sequences > 1:
                raise ValueError(
                    "sched.attention_dp_rank cannot be combined with num_sequences > 1"
                )
        if sched.HasField("attention_dp_relax"):
            if sc is None or not sc.dp_targeting:
                raise ValueError("sched.attention_dp_relax is not supported by this engine")
        if sched.agent_hierarchy:
            if sc is None or not sc.agent_hierarchy:
                raise ValueError("sched.agent_hierarchy is not supported by this engine")
        if sched.HasField("subagent_affinity_id"):
            if sc is None or not sc.subagent_affinity:
                raise ValueError("sched.subagent_affinity_id is not supported by this engine")
            parent_id = sched.subagent_affinity_id
            if not parent_id.strip() or parent_id != parent_id.strip():
                raise ValueError("sched.subagent_affinity_id must be non-empty and trimmed")
            conv_id = sched.conversation_id if sched.HasField("conversation_id") else ""
            if not conv_id.strip() or conv_id != conv_id.strip():
                raise ValueError(
                    "sched.subagent_affinity_id requires a non-empty trimmed sched.conversation_id"
                )
            if int(req.phase) != pb.common_pb2.PHASE_CONTEXT_ONLY:
                raise ValueError(
                    "sched.subagent_affinity_id is supported on PHASE_CONTEXT_ONLY requests only"
                )
        if sched.HasField("conversation_id"):
            if sc is None or not sc.conversation_id:
                raise ValueError("sched.conversation_id is not supported by this engine")
            if not sched.conversation_id.strip():
                raise ValueError("sched.conversation_id must not be empty")

    def _validate_kv(self, req: ProtoMessage) -> None:
        if not req.HasField("kv"):
            return
        caps = self._caps
        kc = caps.kv if caps.HasField("kv") else None
        kv = req.kv
        if kv.HasField("cache_salt"):
            if kc is None or not kc.cache_salt:
                raise ValueError("kv.cache_salt is not supported by this engine")
            if len(kv.cache_salt.encode("utf-8")) > 256:
                raise ValueError("kv.cache_salt must be <= 256 bytes")
        if kv.HasField("retention"):
            if kc is None or not kc.retention:
                raise ValueError("kv.retention is not supported by this engine")
            ret = kv.retention
            if ret.decode_priority > 100:
                raise ValueError(
                    f"kv.retention.decode_priority ({ret.decode_priority}) must be in [0, 100]"
                )
            for idx, rng in enumerate(ret.ranges):
                if rng.priority > 100:
                    raise ValueError(
                        f"kv.retention.ranges[{idx}].priority ({rng.priority}) must be in [0, 100]"
                    )
                if rng.HasField("token_end") and rng.token_end < rng.token_start:
                    raise ValueError(f"kv.retention.ranges[{idx}] token_end < token_start")
            tmode = int(ret.transfer_mode)
            if tmode not in (
                pb.request_pb2.KV_TRANSFER_MODE_DRAM,
                pb.request_pb2.KV_TRANSFER_MODE_GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
            ):
                raise ValueError(f"unknown kv.retention.transfer_mode={tmode}")
            if tmode in (
                pb.request_pb2.KV_TRANSFER_MODE_GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
            ):
                if not ret.HasField("directory") or not ret.directory or not ret.directory.strip():
                    raise ValueError(
                        "kv.retention.directory is required for disk/GDS transfer_mode"
                    )
            if ret.HasField("directory"):
                if ret.directory and "\x00" in ret.directory:
                    raise ValueError("kv.retention.directory must not contain NUL bytes")
                if ret.directory and not ret.directory.strip():
                    raise ValueError("kv.retention.directory must be a non-empty path")
        if kv.HasField("hints"):
            if kc is None or not kc.HasField("hints") or not kc.hints.versions:
                raise ValueError("kv.hints is not supported by this engine")
            if kv.hints.protocol_version not in kc.hints.versions:
                raise ValueError(
                    f"kv.hints.protocol_version={kv.hints.protocol_version!r} not in {list(kc.hints.versions)}"
                )
            if kc.hints.max_bytes > 0 and kv.hints.ByteSize() > kc.hints.max_bytes:
                raise ValueError(
                    f"kv.hints size {kv.hints.ByteSize()} exceeds max_bytes={kc.hints.max_bytes}"
                )

    def _validate_disagg(
        self,
        req: ProtoMessage,
        *,
        parsed_handoff: ProtoMessage | None = None,
        handoff_parse_exc: Exception | None = None,
        handoff_already_parsed: bool = False,
    ) -> None:
        caps = self._caps
        phase = int(req.phase)
        if phase not in (
            pb.common_pb2.PHASE_AGGREGATED,
            pb.common_pb2.PHASE_CONTEXT_ONLY,
            pb.common_pb2.PHASE_GENERATION_ONLY,
        ):
            raise ValueError(f"Unknown disagg phase={phase}")
        if phase == pb.common_pb2.PHASE_AGGREGATED:
            if caps.HasField("disagg") and caps.disagg.phases and phase not in caps.disagg.phases:
                raise ValueError(
                    f"phase={phase} is not in engine CAP-15 phases={list(caps.disagg.phases)}"
                )
            if req.HasField("disagg"):
                raise ValueError("disagg must not be set when phase is PHASE_AGGREGATED")
            return
        if not caps.HasField("disagg"):
            raise ValueError(f"disagg phase={phase} is not supported by this engine")
        dc = caps.disagg
        if phase not in dc.phases:
            raise ValueError(f"phase={phase} is not in engine CAP-15 phases={list(dc.phases)}")
        if not req.HasField("disagg"):
            raise ValueError(f"disagg params are required for phase={phase}")
        dp = req.disagg
        if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            if dp.HasField("handoff"):
                raise ValueError("disagg.handoff must not be set on PHASE_CONTEXT_ONLY")
            if dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
                raise ValueError(
                    "disagg.schedule_style must be explicitly set for PHASE_CONTEXT_ONLY"
                )
            if dp.schedule_style not in dc.schedule_styles:
                raise ValueError(
                    f"disagg.schedule_style={dp.schedule_style} not supported by engine"
                )
            if (
                dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
                and not dp.HasField("request_id")
            ):
                raise ValueError(
                    "disagg.request_id is required for PHASE_CONTEXT_ONLY with GENERATION_FIRST"
                )
        elif phase == pb.common_pb2.PHASE_GENERATION_ONLY:
            if not dp.HasField("handoff") or not dp.handoff.handoff_bytes:
                raise ValueError("disagg.handoff is required for PHASE_GENERATION_ONLY")
            if dc.max_handoff_bytes > 0:
                hsize = dp.handoff.ByteSize()
                if hsize > dc.max_handoff_bytes:
                    raise ValueError(
                        f"disagg.handoff size {hsize} exceeds CAP-15 max_handoff_bytes={dc.max_handoff_bytes}"
                    )
            if handoff_already_parsed and parsed_handoff is not None:
                kv_check = parsed_handoff
            elif handoff_already_parsed and handoff_parse_exc is not None:
                raise ValueError(
                    f"invalid disagg.handoff payload: {handoff_parse_exc}"
                ) from handoff_parse_exc
            else:
                kv_check = pb.disagg_pb2.KvHandoff()
                try:
                    kv_check.ParseFromString(dp.handoff.handoff_bytes)
                except (DecodeError, ValueError, TypeError) as exc:
                    raise ValueError(f"invalid disagg.handoff payload: {exc}") from exc
            if (
                dp.HasField("request_id")
                and kv_check.disagg_request_id != 0
                and int(dp.request_id) != int(kv_check.disagg_request_id)
            ):
                raise ValueError(
                    f"disagg.request_id ({dp.request_id}) != "
                    f"handoff.disagg_request_id ({kv_check.disagg_request_id})"
                )
            gen_first = pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            dp_is_gen_first = dp.schedule_style == gen_first
            kv_is_gen_first = kv_check.schedule_style == gen_first
            if dp_is_gen_first != kv_is_gen_first:
                raise ValueError(
                    "disagg.schedule_style and disagg.handoff.schedule_style must agree "
                    "on SCHEDULE_STYLE_GENERATION_FIRST"
                )
            if (
                not kv_check.first_gen_tokens
                and not dp_is_gen_first
                and not kv_check.HasField("remote_tail_start")
                and not dc.benchmark_gen_only
            ):
                raise ValueError(
                    "disagg.handoff.first_gen_tokens must be non-empty for PHASE_GENERATION_ONLY"
                )
            if kv_check.HasField("remote_tail_start") and not dc.remote_tail:
                raise ValueError("remote_tail handoff is not supported by this gen engine")
            if kv_check.HasField("multimodal"):
                if not dc.multimodal_pd:
                    raise ValueError("handoff.multimodal is not supported by this gen engine")
                mm_ho = kv_check.multimodal
                if len(mm_ho.positions) != len(mm_ho.lengths):
                    raise ValueError(
                        f"handoff.multimodal.positions ({len(mm_ho.positions)}) and "
                        f"lengths ({len(mm_ho.lengths)}) must have equal length"
                    )
                if any(int(v) <= 0 for v in mm_ho.lengths):
                    raise ValueError("handoff.multimodal.lengths entries must be > 0")
                if mm_ho.HasField("mrope_position_ids") != mm_ho.HasField("mrope_position_deltas"):
                    raise ValueError(
                        "handoff.multimodal.mrope_position_ids and mrope_position_deltas "
                        "must be set together"
                    )
            has_expanded = kv_check.HasField("expanded_prompt_tokens") and bool(
                kv_check.expanded_prompt_tokens.tokens
            )
            if caps.HasField("model"):
                vocab_limit = int(caps.model.vocab_size) if caps.model.vocab_size > 0 else 0
                if has_expanded and vocab_limit > 0:
                    for tok in kv_check.expanded_prompt_tokens.tokens:
                        if tok < 0 or tok >= vocab_limit:
                            raise ValueError(
                                f"handoff.expanded_prompt_tokens token id {tok} is out of vocab "
                                f"range [0, {vocab_limit})"
                            )
                ho_prompt_len = (
                    len(kv_check.expanded_prompt_tokens.tokens)
                    if has_expanded
                    else len(req.prompt_tokens)
                )
                cp_size = (
                    max(1, int(caps.parallel.cp))
                    if caps.HasField("parallel") and caps.parallel.cp
                    else 1
                )
                eff_ho_prompt_len = ho_prompt_len // cp_size
                if caps.model.max_seq_len > 0 and eff_ho_prompt_len >= caps.model.max_seq_len:
                    raise ValueError(
                        f"This model's maximum context length is {caps.model.max_seq_len} tokens. "
                        f"However, your messages resulted in {ho_prompt_len} tokens."
                    )
        # Disagg combination checks
        sp = req.sampling if req.HasField("sampling") else None
        if sp is not None:
            num_seq = int(sp.num_sequences) if sp.num_sequences else 1
            max_disagg_n = int(dc.max_num_sequences) if dc.max_num_sequences else 1
            if num_seq > max_disagg_n:
                raise ValueError(
                    f"sampling.num_sequences={num_seq} exceeds disagg max_num_sequences={max_disagg_n}"
                )
            beam_w = _effective_beam_width(sp)
            max_disagg_beam = int(dc.max_beam_width) if dc.max_beam_width else 1
            if beam_w > max_disagg_beam:
                raise ValueError(
                    f"sampling.beam_width={beam_w} exceeds disagg max_beam_width={max_disagg_beam}"
                )
        if req.HasField("mm") and req.mm.mode != pb.request_pb2.MULTIMODAL_MODE_NONE:
            if not dc.multimodal_pd:
                raise ValueError(
                    "multimodal disagg (multimodal_pd) is not supported by this engine"
                )
        if req.HasField("output") and req.output.HasField("tensors"):
            if req.output.tensors.routed_experts and not dc.routed_experts:
                raise ValueError("routed_experts in disagg is not supported by this engine")
            if (
                phase == pb.common_pb2.PHASE_CONTEXT_ONLY
                and req.output.tensors.generation_logits
                and not dc.first_gen_logits
            ):
                raise ValueError("first_gen_logits in disagg is not supported by this engine")


ClientCapabilities = CapabilityCache
