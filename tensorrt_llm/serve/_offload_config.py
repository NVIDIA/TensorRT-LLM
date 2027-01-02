# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Secret filtering, file validation and asset resolution for offloaded GEN launches."""

from __future__ import annotations

import dataclasses
import os
import stat
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from tensorrt_llm.logger import logger


def _is_local_path_value(value: Optional[str]) -> bool:
    """Return True if ``value`` refers to an existing local filesystem path on this host."""
    return isinstance(value, (str, Path)) and bool(str(value)) and os.path.exists(str(value))


def _resolve_effective_gen_asset(
    asset_name: str,
    gen_value: Optional[str],
    *,
    is_local_on_gen: Optional[bool],
    coord_equivalent: Optional[str] = None,
    same_as_resolved: Optional[str] = None,
) -> Optional[str]:
    """Resolve one effective GEN model/tokenizer asset on the coordinator before spawning children.

    Preserves explicit ``None`` values and HuggingFace Hub repo IDs (when
    ``is_local_on_gen`` is False), distinguishes GEN-local relative directories
    from Hub IDs via ``is_local_on_gen``, uses only an explicitly identified
    coordinator GEN equivalent (never an arbitrary CTX checkpoint), and fails
    fast naming the required GEN mount when no reachable path exists.
    """
    if gen_value is None:
        return None
    raw = str(gen_value)
    if not raw:
        return None
    local_on_gen = bool(is_local_on_gen) if is_local_on_gen is not None else os.path.isabs(raw)
    if not local_on_gen:
        return raw
    if os.path.exists(raw):
        return raw
    for candidate in (same_as_resolved, coord_equivalent):
        if not isinstance(candidate, (str, Path)):
            continue
        cand = str(candidate)
        if not cand or cand == raw:
            continue
        if os.path.exists(cand) or (not os.path.isabs(cand) and not cand.startswith((".", "/"))):
            logger.info(
                f"Offload GEN {asset_name} {raw!r} is unreachable on coordinator; "
                f"using coordinator equivalent {cand!r}"
            )
            return cand
    raise ValueError(
        f"Offload GEN {asset_name} {raw!r} does not exist on the coordinator node and "
        f"no reachable coordinator equivalent is configured in generation_servers. "
        f"Mount {raw!r} at the same path on the coordinator, or use separate coordinator "
        f"and GEN disaggregated YAMLs in the same rendezvous parent directory with matching "
        f"TRTLLM_DISAGG_DEPLOYMENT_ID and the coordinator-reachable path in generation_servers."
    )


def _resolve_coordinator_path(
    primary: Optional[str],
    *fallbacks: Optional[str],
) -> Optional[str]:
    """Resolve a model or tokenizer path on the coordinator node.

    Preserves HuggingFace repo IDs (non-absolute paths) and locally reachable
    paths. When ``primary`` is an absolute path that does not exist on the
    coordinator (e.g. a GEN node's local NVMe ``/raid/...`` cache), falls back
    to the first usable coordinator-side path.
    """

    def _is_missing_abs(p: Optional[str]) -> bool:
        return isinstance(p, str) and bool(p) and os.path.isabs(p) and not os.path.exists(p)

    candidates = [str(p) for p in (primary, *fallbacks) if isinstance(p, (str, Path)) and str(p)]
    for candidate in candidates:
        if not _is_missing_abs(candidate):
            if primary and candidate != str(primary):
                logger.info(
                    f"Offload path {str(primary)!r} is unreachable on coordinator; "
                    f"falling back to {candidate!r}"
                )
            return candidate
    return candidates[0] if candidates else None


def _open_verified_regular_file(path: str) -> int:
    """Open a non-symlink regular file owned by this UID (same trust bar as _ensure_private_dir)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(
            f"Offload config must be a readable regular file, not a symlink: {path!r}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Offload config path is not a regular file: {path!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Offload config {path!r} is owned by uid {st.st_uid}, expected {os.getuid()}"
            )
    except Exception:
        os.close(fd)
        raise
    return fd


def _resolve_standalone_config_path(dl: dict[str, Any], local_disagg_cfg_file: str) -> str:
    """Resolve a GEN-published standalone config path on the coordinator node."""
    raw_sc = str(dl["standalone_config_file"])
    gen_disagg = dl.get("disagg_config_file")
    if isinstance(gen_disagg, str) and gen_disagg and local_disagg_cfg_file:
        gen_dir = os.path.dirname(os.path.abspath(gen_disagg))
        coord_dir = os.path.dirname(os.path.abspath(local_disagg_cfg_file))
        if gen_dir != coord_dir:
            try:
                rel = os.path.relpath(os.path.abspath(raw_sc), gen_dir)
            except ValueError:
                rel = ""
            if rel and not os.path.isabs(rel) and rel != ".." and not rel.startswith(".." + os.sep):
                remapped = os.path.normpath(os.path.join(coord_dir, rel))
                if os.path.lexists(remapped):
                    return remapped
    return raw_sc


_STANDALONE_STRIP_LLM_ARG_KEYS = frozenset(
    (
        "internal_request_auth_key",
        "runtime_control_api_key",
        "rl_control_api_key",
        "watermark_config",
        "metadata_server_config",
        "_offload_frontend_config",
        "mpi_session",
        "router",
        "disagg_cluster",
        "env_overrides",
        "build_config",
        "offload_generation_frontend_disagg_config",
        "offload_generation_frontend_instance_idx",
    )
)

_SECRET_EXACT_KEYS = frozenset(
    (
        "key",
        "secret",
        "password",
        "passwd",
        "passphrase",
        "private_key",
        "auth_key",
        "api_key",
        "access_key",
        "secret_key",
        "signing_key",
        "hmac_key",
        "encryption_key",
        "client_secret",
        "access_token",
        "refresh_token",
        "bearer_token",
        "auth_token",
        "api_token",
    )
)

_SECRET_KEY_SUFFIXES = (
    "_auth_key",
    "_api_key",
    "_secret_key",
    "_private_key",
    "_hmac_key",
    "_signing_key",
    "_encryption_key",
    "_secret",
    "_password",
    "_passwd",
    "_passphrase",
    "_credential",
    "_credentials",
    "_access_token",
    "_refresh_token",
    "_bearer_token",
    "_auth_token",
    "_api_token",
)


def _is_secret_config_key(name: str) -> bool:
    low = str(name).strip().lower()
    return low in _SECRET_EXACT_KEYS or low.endswith(_SECRET_KEY_SUFFIXES)


def _is_secret_pydantic_field(field_name: str, field_info: Any) -> bool:
    if _is_secret_config_key(field_name):
        return True
    if getattr(field_info, "repr", True) is False:
        return True
    extra = getattr(field_info, "json_schema_extra", None)
    if isinstance(extra, dict):
        telemetry = extra.get("telemetry")
        if isinstance(telemetry, dict) and telemetry.get("exclude") is True:
            return True
    return False


def _is_secret_value(val: Any) -> bool:
    cls = type(val)
    return cls.__name__ in ("SecretStr", "SecretBytes") and getattr(
        cls, "__module__", ""
    ).startswith("pydantic")


def _to_jsonable_config_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if _is_secret_value(val):
        return None
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Enum):
        return val.value
    if hasattr(val, "model_dump") and callable(val.model_dump):
        model_fields = getattr(type(val), "model_fields", None)
        if isinstance(model_fields, dict):
            excluded = {
                fname
                for fname, finfo in model_fields.items()
                if _is_secret_pydantic_field(fname, finfo)
                or _is_secret_value(getattr(val, fname, None))
            }
            out: dict[str, Any] = {}
            for fname in model_fields:
                if fname in excluded or fname in _STANDALONE_STRIP_LLM_ARG_KEYS:
                    continue
                fval = getattr(val, fname, None)
                if _is_secret_value(fval):
                    continue
                out[fname] = _to_jsonable_config_value(fval)
            extra_vals = getattr(val, "__pydantic_extra__", None)
            if isinstance(extra_vals, dict):
                for ek, ev in extra_vals.items():
                    ek_s = str(ek)
                    if (
                        ek_s in _STANDALONE_STRIP_LLM_ARG_KEYS
                        or _is_secret_config_key(ek_s)
                        or _is_secret_value(ev)
                    ):
                        continue
                    out[ek_s] = _to_jsonable_config_value(ev)
            return out
        return _to_jsonable_config_value(val.model_dump(mode="json"))
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        out_dc: dict[str, Any] = {}
        for f in dataclasses.fields(val):
            if (
                not f.repr
                or f.name in _STANDALONE_STRIP_LLM_ARG_KEYS
                or _is_secret_config_key(f.name)
            ):
                continue
            fval = getattr(val, f.name)
            if _is_secret_value(fval):
                continue
            out_dc[f.name] = _to_jsonable_config_value(fval)
        return out_dc
    if isinstance(val, dict):
        out_d: dict[str, Any] = {}
        for k, v in val.items():
            ks = str(k)
            if (
                ks in _STANDALONE_STRIP_LLM_ARG_KEYS
                or _is_secret_config_key(ks)
                or _is_secret_value(v)
            ):
                continue
            out_d[ks] = _to_jsonable_config_value(v)
        return out_d
    if isinstance(val, (list, tuple, set, frozenset)):
        return [_to_jsonable_config_value(v) for v in val if not _is_secret_value(v)]
    return str(val)


def serialize_effective_llm_args(llm_args: dict[str, Any]) -> dict[str, Any]:
    """Serialize resolved non-secret ``llm_args``, stripping secret and engine-only keys."""
    out: dict[str, Any] = {}
    for k, v in llm_args.items():
        ks = str(k)
        if ks in _STANDALONE_STRIP_LLM_ARG_KEYS or _is_secret_config_key(ks) or _is_secret_value(v):
            continue
        out[ks] = _to_jsonable_config_value(v)
    return out


def _resolve_manifest_input_tokenizer(llm_args: Any) -> Optional[str]:
    """Return GEN's explicit input tokenizer (nullable), never substituting postprocess_tokenizer_dir."""
    if getattr(llm_args, "skip_tokenizer_init", False):
        return None
    for candidate in (
        getattr(llm_args, "_configured_tokenizer", None),
        getattr(llm_args, "tokenizer", None),
    ):
        if isinstance(candidate, (str, Path)) and str(candidate):
            return str(candidate)
    return None


def _resolve_manifest_postprocess_tokenizer_dir(llm_args: Any) -> Optional[str]:
    """Return GEN's explicit output-only postprocess_tokenizer_dir (nullable)."""
    if getattr(llm_args, "skip_tokenizer_init", False):
        return None
    ppw_tok = getattr(llm_args, "postprocess_tokenizer_dir", None)
    return str(ppw_tok) if isinstance(ppw_tok, (str, Path)) and str(ppw_tok) else None


def _resolve_manifest_tokenizer_dir(llm_args: Any) -> Optional[str]:
    """Resolve a JSON-serializable tokenizer path/identifier for the coordinator PPW."""
    if getattr(llm_args, "skip_tokenizer_init", False):
        return None
    ppw_tok = _resolve_manifest_postprocess_tokenizer_dir(llm_args)
    if ppw_tok is not None:
        return ppw_tok
    in_tok = _resolve_manifest_input_tokenizer(llm_args)
    if in_tok is not None:
        return in_tok
    tok_obj = getattr(llm_args, "tokenizer", None)
    if tok_obj is not None:
        inner = getattr(tok_obj, "tokenizer", tok_obj)
        name_or_path = getattr(inner, "name_or_path", None)
        if isinstance(name_or_path, (str, Path)) and str(name_or_path):
            return str(name_or_path)
    model_val = getattr(llm_args, "model", None)
    return str(model_val) if isinstance(model_val, (str, Path)) and str(model_val) else None


def _apply_resolved_gen_spec(target: dict[str, Any], spec: dict[str, Any]) -> None:
    """Apply coordinator-resolved GEN model and tokenizer fields without conflating input/output."""
    if spec.get("model") is not None:
        target["model"] = spec["model"]
    if "skip_tokenizer_init" in spec:
        target["skip_tokenizer_init"] = bool(spec["skip_tokenizer_init"])
    if "tokenizer_mode" in spec and spec["tokenizer_mode"] is not None:
        target["tokenizer_mode"] = spec["tokenizer_mode"]
    if "custom_tokenizer" in spec:
        target["custom_tokenizer"] = spec["custom_tokenizer"]
    if "input_tokenizer" in spec:
        target["tokenizer"] = spec["input_tokenizer"]
    if "postprocess_tokenizer_dir" in spec:
        target["postprocess_tokenizer_dir"] = spec["postprocess_tokenizer_dir"]


def _apply_coordinator_model_fallbacks(other: dict[str, Any], spec: dict[str, Any]) -> None:
    """Rewrite GEN-only unreachable paths in ``other`` using resolved spec fields."""
    if "input_tokenizer" in spec or "postprocess_tokenizer_dir" in spec:
        _apply_resolved_gen_spec(other, spec)
        return
    resolved_model = _resolve_coordinator_path(other.get("model"), spec.get("model"))
    if resolved_model is not None:
        other["model"] = resolved_model
    if other.get("tokenizer") is not None:
        resolved_tok = _resolve_coordinator_path(
            other.get("tokenizer"), spec.get("tokenizer"), other.get("model")
        )
        if resolved_tok is not None:
            other["tokenizer"] = resolved_tok
    if other.get("postprocess_tokenizer_dir") is not None:
        other["postprocess_tokenizer_dir"] = _resolve_coordinator_path(
            other.get("postprocess_tokenizer_dir"),
            spec.get("tokenizer"),
            other.get("tokenizer"),
            other.get("model"),
        )


def resolve_frontend_launch(
    manifest: dict[str, Any],
    *,
    local_port: int,
    coordinator_config_file: Optional[str],
    fallback_model: Optional[str],
    fallback_tokenizer_dir: Optional[str],
    fallback_postprocess_tokenizer_dir: Optional[str],
) -> tuple[dict[str, Any], Optional[str]]:
    """Resolve the frontend and PPW from one manifest before spawning either."""
    # Resolve each effective GEN asset once before starting any children.
    skip_tok = bool(manifest.get("skip_tokenizer_init", False))
    raw_manifest_model = manifest.get("model")
    eff_model = _resolve_effective_gen_asset(
        "model",
        raw_manifest_model,
        is_local_on_gen=manifest.get("model_is_local_path"),
        coord_equivalent=fallback_model,
    )
    has_split_toks = "input_tokenizer" in manifest or "postprocess_tokenizer_dir" in manifest
    raw_in_tok = manifest.get("input_tokenizer")
    raw_ppw_out = manifest.get("postprocess_tokenizer_dir")
    eff_input_tok: Optional[str] = None
    eff_postproc_tok: Optional[str] = None
    if skip_tok:
        ppw_tokenizer_dir: Optional[str] = None
    elif raw_in_tok or raw_ppw_out:
        eff_input_tok = _resolve_effective_gen_asset(
            "tokenizer",
            raw_in_tok,
            is_local_on_gen=manifest.get("input_tokenizer_is_local_path"),
            coord_equivalent=fallback_tokenizer_dir,
            same_as_resolved=(
                eff_model if raw_in_tok and raw_in_tok == raw_manifest_model else None
            ),
        )
        same_ppw_resolved: Optional[str] = None
        if raw_ppw_out and raw_ppw_out == raw_manifest_model:
            same_ppw_resolved = eff_model
        elif raw_ppw_out and raw_ppw_out == raw_in_tok:
            same_ppw_resolved = eff_input_tok
        eff_postproc_tok = _resolve_effective_gen_asset(
            "postprocess_tokenizer_dir",
            raw_ppw_out,
            is_local_on_gen=manifest.get("postprocess_tokenizer_dir_is_local_path"),
            coord_equivalent=fallback_postprocess_tokenizer_dir,
            same_as_resolved=same_ppw_resolved,
        )
        ppw_tokenizer_dir = eff_postproc_tok or eff_input_tok
    else:
        # A tokenizer object's name_or_path is published only in tokenizer_dir.
        raw_manifest_tok = manifest.get("tokenizer_dir")
        coord_tok = fallback_postprocess_tokenizer_dir or fallback_tokenizer_dir
        if not has_split_toks:
            # Preserve the model fallback for legacy manifests.
            coord_tok = coord_tok or fallback_model
        ppw_tokenizer_dir = _resolve_effective_gen_asset(
            "tokenizer_dir",
            raw_manifest_tok,
            is_local_on_gen=manifest.get("tokenizer_dir_is_local_path"),
            coord_equivalent=coord_tok,
            same_as_resolved=(eff_model if raw_manifest_tok == raw_manifest_model else None),
        )
        if has_split_toks and ppw_tokenizer_dir is None:
            ppw_tokenizer_dir = eff_model

    dl = manifest["disagg_launch"]
    local_cfg_file = coordinator_config_file or dl["disagg_config_file"]
    fe_spec_dict: dict[str, Any] = {
        "disagg_config_file": local_cfg_file,
        "model": eff_model,
        "skip_tokenizer_init": skip_tok,
        "host": "127.0.0.1",
        "port": local_port,
        "gpus_per_node": int(manifest["gpus_per_node"]),
    }
    if manifest.get("served_model_id"):
        fe_spec_dict["served_model_id"] = str(manifest["served_model_id"])
    if manifest.get("tokenizer_mode") is not None:
        fe_spec_dict["tokenizer_mode"] = manifest["tokenizer_mode"]
    if "custom_tokenizer" in manifest:
        fe_spec_dict["custom_tokenizer"] = manifest["custom_tokenizer"]
    if has_split_toks or skip_tok:
        fe_spec_dict["input_tokenizer"] = eff_input_tok
        fe_spec_dict["postprocess_tokenizer_dir"] = eff_postproc_tok
    else:
        fe_spec_dict["tokenizer"] = ppw_tokenizer_dir
    if isinstance(dl.get("standalone_effective_llm_args"), dict):
        fe_spec_dict["standalone_effective_llm_args"] = serialize_effective_llm_args(
            dl["standalone_effective_llm_args"]
        )
        if dl.get("standalone_serve_options"):
            fe_spec_dict["standalone_serve_options"] = dl["standalone_serve_options"]
    elif dl.get("standalone_config_file"):
        fe_spec_dict["standalone_config_file"] = _resolve_standalone_config_path(dl, local_cfg_file)
        if dl.get("standalone_serve_options"):
            fe_spec_dict["standalone_serve_options"] = dl["standalone_serve_options"]
    return fe_spec_dict, ppw_tokenizer_dir
