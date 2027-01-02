# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Translate typed control-plane statistics to and from native metrics."""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import datetime

from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.message import Message

from ...contracts.engine.v1.bindings import stats_pb2

_NATIVE_STATS_NAMES = {
    "IterationStats": {
        "iter_latency_ms": "iterLatencyMS",
        "new_active_requests_queue_latency_ms": "newActiveRequestsQueueLatencyMS",
        "gpu_mem_usage_bytes": "gpuMemUsage",
        "cpu_mem_usage_bytes": "cpuMemUsage",
        "pinned_mem_usage_bytes": "pinnedMemUsage",
        "kv": "kvCacheStats",
        "cross_kv": "crossKvCacheStats",
        "static_batching": "staticBatchingStats",
        "inflight_batching": "inflightBatchingStats",
        "spec_decoding": "specDecodingStats",
        "host_step_ms": "hostStepTimeMS",
        "prev_device_step_ms": "prevDeviceStepTimeMS",
        "gpu_forward_ms": "gpuForwardTimeMS",
    },
    "IterSpecDecodingStats": {"iter_latency_ms": "iterLatencyMS"},
    "RequestIterationStats": {
        "engine_request_id": "id",
        "avg_decoded_tokens_per_iter": "avgNumDecodedTokensPerIter",
        "dis_serving": "disServingStats",
        "alloc_total_blocks": "allocTotalBlocksPerRequest",
        "alloc_new_blocks": "allocNewBlocksPerRequest",
        "reused_blocks": "reusedBlocksPerRequest",
        "missed_blocks": "missedBlocksPerRequest",
        "kv_cache_hit_rate": "kvCacheHitRatePerRequest",
    },
    "DisServingRequestStats": {
        "kv_transfer_ms": "kvCacheTransferMS",
        "kv_size_bytes": "kvCacheSize",
    },
}
_ENUM_PREFIX = {"stage": "REQUEST_STAGE_", "scheduler_mode": "SCHEDULER_MODE_"}


@dataclasses.dataclass(frozen=True, slots=True)
class _FieldPlan:
    proto_name: str
    native_name: str
    is_message: bool
    is_repeated: bool
    has_presence: bool
    default_value: object
    is_bytes: bool
    enum_by_str: dict[str, int] | None
    enum_by_num: dict[int, str] | None


@dataclasses.dataclass(frozen=True, slots=True)
class _MessagePlan:
    fields: tuple[_FieldPlan, ...]
    by_field: dict[FieldDescriptor, _FieldPlan]


_PLAN_CACHE: dict[Descriptor, _MessagePlan] = {}


def _get_message_plan(descriptor: Descriptor) -> _MessagePlan:
    plan = _PLAN_CACHE.get(descriptor)
    if plan is not None:
        return plan
    overrides = _NATIVE_STATS_NAMES.get(descriptor.name, {})
    fields: list[_FieldPlan] = []
    by_field: dict[FieldDescriptor, _FieldPlan] = {}
    for field in descriptor.fields:
        native_name = overrides.get(field.name, field.json_name)
        enum_by_str: dict[str, int] | None = None
        enum_by_num: dict[int, str] | None = None
        if field.enum_type is not None:
            prefix = _ENUM_PREFIX[field.name]
            enum_by_str = {}
            enum_by_num = {}
            for ev in field.enum_type.values:
                short = ev.name.removeprefix(prefix)
                enum_by_str[short] = ev.number
                enum_by_num[ev.number] = short if field.name == "stage" else short.lower()
        fp = _FieldPlan(
            proto_name=field.name,
            native_name=native_name,
            is_message=field.message_type is not None,
            is_repeated=field.is_repeated,
            has_presence=field.has_presence,
            default_value=field.default_value,
            is_bytes=field.type == FieldDescriptor.TYPE_BYTES,
            enum_by_str=enum_by_str,
            enum_by_num=enum_by_num,
        )
        fields.append(fp)
        by_field[field] = fp
    plan = _MessagePlan(fields=tuple(fields), by_field=by_field)
    _PLAN_CACHE[descriptor] = plan
    return plan


def _parse_wall_time_unix_ms(timestamp: object) -> int | None:
    if not timestamp:
        return None
    if not isinstance(timestamp, str):
        # Preserve exact TypeError semantics of datetime.fromisoformat(timestamp).
        datetime.fromisoformat(timestamp)  # type: ignore[arg-type]
    try:
        # Fast path for the hot native format "%m-%d-%Y %H:%M:%S.%f" (requires "." + 1..6 digits).
        if (
            len(timestamp) >= 21
            and timestamp[2] == "-"
            and timestamp[5] == "-"
            and timestamp[10] == " "
            and timestamp[13] == ":"
            and timestamp[16] == ":"
            and timestamp[19] == "."
            and 1 <= len(timestamp) - 20 <= 6
            and timestamp[20:].isascii()
            and timestamp[20:].isdigit()
        ):
            iso = f"{timestamp[6:10]}-{timestamp[0:2]}-{timestamp[3:5]}{timestamp[10:]}"
            try:
                dt = datetime.fromisoformat(iso)
            except ValueError:
                dt = datetime.strptime(timestamp, "%m-%d-%Y %H:%M:%S.%f")
        else:
            try:
                dt = datetime.fromisoformat(timestamp)
            except ValueError:
                dt = datetime.strptime(timestamp, "%m-%d-%Y %H:%M:%S.%f")
        wall_ms = int(dt.timestamp() * 1000)
        return wall_ms if wall_ms >= 0 else None
    except (ValueError, OverflowError, OSError):
        return None


def _encode_stats_fields(msg: Message, row: dict) -> dict:
    plan = _get_message_plan(msg.DESCRIPTOR)
    extras = row.copy()
    for fp in plan.fields:
        key = fp.native_name
        value = row.get(key)
        if value is None:
            continue

        if fp.is_message:
            child = getattr(msg, fp.proto_name)
            if fp.is_repeated:
                remainder = [_encode_stats_fields(child.add(), item) for item in value]
            else:
                child.SetInParent()
                remainder = _encode_stats_fields(child, value)
            if any(remainder):
                extras[key] = remainder
                continue
        else:
            if fp.enum_by_str is not None and isinstance(value, str):
                enum_num = fp.enum_by_str.get(value.upper())
                if enum_num is None:
                    continue
                value = enum_num
            if (
                not fp.has_presence
                and value == fp.default_value
                and (
                    (
                        type(value) is type(fp.default_value)
                        and (not isinstance(value, float) or math.copysign(1.0, value) > 0.0)
                    )
                    or (isinstance(fp.default_value, float) and type(value) is int)
                )
            ):
                # Native statistics include zero-valued scalars that have implicit
                # presence on the wire. Preserve the keys for dictionary consumers
                # without redundant protobuf setattr calls.
                continue
            setattr(msg, fp.proto_name, value)
            if not fp.has_presence and value == fp.default_value:
                continue
        extras.pop(key)
    return extras


def iteration_stats_from_native(row: dict) -> stats_pb2.IterationStats:
    msg = stats_pb2.IterationStats()
    extras = _encode_stats_fields(msg, row)
    wall_ms = _parse_wall_time_unix_ms(row.get("timestamp"))
    if wall_ms is not None:
        try:
            msg.wall_time_unix_ms = wall_ms
        except (ValueError, OverflowError, OSError):
            pass
    # Older per-worker rows use attentionDpRank. Keep that key for callers.
    if "rank" not in row and row.get("attentionDpRank") is not None:
        msg.rank = row["attentionDpRank"]
    kv_stats = extras.pop("kvIterStats", None)
    if kv_stats is not None:
        msg.kv_iter_stats_json = json.dumps(
            kv_stats, separators=(",", ":"), sort_keys=True
        ).encode()
    if extras:
        msg.native_extra_json = json.dumps(extras, separators=(",", ":"), sort_keys=True).encode()
    return msg


def _decode_stats_fields(msg: Message, extras: dict) -> dict:
    plan = _get_message_plan(msg.DESCRIPTOR)
    by_field = plan.by_field
    row = extras.copy()
    for field, value in msg.ListFields():
        fp = by_field[field]
        key = fp.native_name
        if fp.is_message:
            if fp.is_repeated:
                items = row.get(key)
                if items is None:
                    row[key] = [_decode_stats_fields(child, {}) for child in value]
                else:
                    row[key] = [
                        _decode_stats_fields(child, extra) for child, extra in zip(value, items)
                    ]
            else:
                row[key] = _decode_stats_fields(value, row.get(key, {}))
        elif fp.enum_by_num is not None:
            name = fp.enum_by_num.get(value)
            if name is not None:
                row.setdefault(key, name)
        elif not fp.is_bytes:
            row.setdefault(key, value)
    return row


def iteration_stats_to_native(msg: stats_pb2.IterationStats) -> dict:
    extras = json.loads(msg.native_extra_json) if msg.HasField("native_extra_json") else {}
    row = _decode_stats_fields(msg, extras)
    if msg.HasField("kv_iter_stats_json"):
        row["kvIterStats"] = json.loads(msg.kv_iter_stats_json)
    if "attentionDpRank" in row:
        row.pop("rank", None)
    return row


def _encode_block_hash(value: object) -> tuple[int | None, bytes | None]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value, None
    if isinstance(value, (bytes, bytearray)):
        return None, bytes(value)
    if isinstance(value, str):
        return None, bytes.fromhex(value)
    raise TypeError(f"Unsupported KV block hash type: {type(value).__name__}")


def _encode_stored_block(data: dict, *, skip_mm_keys: bool = False) -> stats_pb2.KvStoredBlock:
    hash_u64, hash_bytes = _encode_block_hash(data["block_hash"])
    msg = stats_pb2.KvStoredBlock(cache_level=data["cache_level"], priority=data["priority"])
    if hash_bytes is not None:
        msg.block_hash_bytes = hash_bytes
    else:
        assert hash_u64 is not None
        msg.block_hash = hash_u64
    for field in ("lora_id", "cache_salt"):
        if data.get(field) is not None:
            setattr(msg, field, data[field])
    for token in data["tokens"]:
        tid_u, tid_bytes = _encode_block_hash(token["token_id"])
        if tid_bytes is not None:
            msg.tokens.add(token_id_bytes=tid_bytes, token_extra_id=token["token_extra_id"])
        else:
            assert tid_u is not None
            msg.tokens.add(token_id=tid_u, token_extra_id=token["token_extra_id"])
    if skip_mm_keys:
        return msg
    for key in data.get("mm_keys") or ():
        mm_key = msg.mm_keys.add(start_offset=key["start_offset"])
        if key.get("uuid") is not None:
            mm_key.uuid = key["uuid"]
        raw_hash = key["hash"]
        parsed = None
        if raw_hash:
            try:
                candidate = bytes.fromhex(raw_hash)
                if candidate.hex() == raw_hash:
                    parsed = candidate
            except ValueError:
                pass
        if parsed is not None:
            mm_key.hash = parsed
        elif key.get("uuid") is None:
            mm_key.uuid = raw_hash
        elif raw_hash != key["uuid"]:
            raise ValueError(
                "KV event mm_key cannot represent both a non-digest hash and a distinct uuid"
            )
    return msg


def _encode_native_mm_keys(block_obj: object, msg: stats_pb2.KvStoredBlock) -> bool:
    """Populate mm_keys directly from a native V1/V2 KVCacheStoredBlockData object."""
    raw_keys = getattr(block_obj, "mm_keys", None)
    if raw_keys is None:
        return False
    encoded: list[stats_pb2.KvMmKey] = []
    for raw_key in raw_keys:
        if not isinstance(raw_key, (tuple, list)) or len(raw_key) < 2:
            return False
        preserve_digest_hash = len(raw_key) == 4 and bool(raw_key[3])
        hash_array = raw_key[0]
        start_offset = int(raw_key[1])
        uuid = raw_key[2] if len(raw_key) >= 3 else None
        digest_bytes = bytes(hash_array)
        mm_key = stats_pb2.KvMmKey(start_offset=start_offset)
        if uuid is not None and not preserve_digest_hash:
            # Native V1 key: UUID replaces the content digest (keep hash empty so typed
            # consumers see uuid without mistaking UUID bytes for a content digest).
            mm_key.uuid = str(uuid)
        else:
            mm_key.hash = digest_bytes
            if uuid is not None:
                mm_key.uuid = str(uuid)
        encoded.append(mm_key)
    msg.mm_keys.extend(encoded)
    return True


def kv_event_from_native(row: dict, *, native_event: object = None) -> stats_pb2.KvEvent:
    data = row["data"]
    kind = data["type"]
    msg = stats_pb2.KvEvent(
        event_id=row["event_id"],
        window_size=row["window_size"],
        kind=stats_pb2.KvEventKind.Value(f"KV_EVENT_KIND_{kind.upper()}"),
    )
    for field, key in (
        ("layer_group", "layer_group_id"),
        ("dp_rank", "attention_dp_rank"),
        ("hash_algo", "hash_algo"),
    ):
        if row.get(key) is not None:
            setattr(msg, field, row[key])
    if kind == "created":
        msg.created.num_blocks_per_cache_level.extend(data["num_blocks_per_cache_level"])
    elif kind == "stored":
        msg.stored.SetInParent()
        if data["parent_hash"] is not None:
            parent_u64, parent_bytes = _encode_block_hash(data["parent_hash"])
            if parent_bytes is not None:
                msg.stored.parent_hash_bytes = parent_bytes
            else:
                assert parent_u64 is not None
                msg.stored.parent_hash = parent_u64
        native_blocks = (
            getattr(getattr(native_event, "data", None), "blocks", None)
            if native_event is not None and not isinstance(native_event, dict)
            else None
        )
        for idx, block in enumerate(data["blocks"]):
            native_block = (
                native_blocks[idx]
                if native_blocks is not None and idx < len(native_blocks)
                else None
            )
            if native_block is not None:
                block_msg = _encode_stored_block(block, skip_mm_keys=True)
                if not _encode_native_mm_keys(native_block, block_msg):
                    block_msg = _encode_stored_block(block)
                native_lora_id = getattr(native_block, "lora_id", None)
                if native_lora_id is not None and not block_msg.HasField("lora_id"):
                    block_msg.lora_id = int(native_lora_id)
            else:
                block_msg = _encode_stored_block(block)
            msg.stored.blocks.append(block_msg)
    elif kind == "removed":
        msg.removed.SetInParent()
        for bh in data["block_hashes"]:
            bh_u64, bh_bytes = _encode_block_hash(bh)
            if bh_bytes is not None:
                msg.removed.block_hash_bytes.append(bh_bytes)
            else:
                assert bh_u64 is not None
                msg.removed.block_hashes.append(bh_u64)
        if msg.removed.block_hashes and msg.removed.block_hash_bytes:
            raise ValueError("KvEventRemoved cannot mix 64-bit integer and byte block hashes")
    elif kind == "updated":
        bh_u64, bh_bytes = _encode_block_hash(data["block_hash"])
        if bh_bytes is not None:
            msg.updated.block_hash_bytes = bh_bytes
        else:
            assert bh_u64 is not None
            msg.updated.block_hash = bh_u64
        for field in ("cache_level", "priority"):
            if diff := data.get(field):
                getattr(msg.updated, field).CopyFrom(
                    stats_pb2.KvEventIntDiff(
                        old_value=diff["old_value"], new_value=diff["new_value"]
                    )
                )
    else:
        msg.all_cleared.SetInParent()
    return msg


def _decode_stored_block(block: stats_pb2.KvStoredBlock) -> dict:
    keys = []
    for key in block.mm_keys:
        decoded = {
            "type": "mm_key",
            "start_offset": key.start_offset,
            "hash": key.hash.hex() if key.hash else key.uuid,
        }
        if key.hash and key.HasField("uuid"):
            decoded["uuid"] = key.uuid
        keys.append(decoded)
    data = {
        "type": "stored_block",
        "block_hash": (
            block.block_hash_bytes.hex() if block.HasField("block_hash_bytes") else block.block_hash
        ),
        "tokens": [
            {
                "type": "unique_token",
                "token_id": (
                    t.token_id_bytes.hex() if t.HasField("token_id_bytes") else t.token_id
                ),
                "token_extra_id": t.token_extra_id,
            }
            for t in block.tokens
        ],
        "cache_salt": block.cache_salt if block.HasField("cache_salt") else None,
        "cache_level": block.cache_level,
        "priority": block.priority,
        "mm_keys": keys,
    }
    if block.HasField("lora_id"):
        data["lora_id"] = block.lora_id
    return data


def kv_event_to_native(msg: stats_pb2.KvEvent) -> dict:
    kind = msg.WhichOneof("data")
    data = {"type": kind}
    if kind == "created":
        data["num_blocks_per_cache_level"] = list(msg.created.num_blocks_per_cache_level)
    elif kind == "stored":
        stored = msg.stored
        if stored.HasField("parent_hash_bytes"):
            data["parent_hash"] = stored.parent_hash_bytes.hex()
        elif stored.HasField("parent_hash"):
            data["parent_hash"] = stored.parent_hash
        else:
            data["parent_hash"] = None
        data["blocks"] = [_decode_stored_block(block) for block in stored.blocks]
    elif kind == "removed":
        data["block_hashes"] = (
            [h.hex() for h in msg.removed.block_hash_bytes]
            if msg.removed.block_hash_bytes
            else list(msg.removed.block_hashes)
        )
    elif kind == "updated":
        data["block_hash"] = (
            msg.updated.block_hash_bytes.hex()
            if msg.updated.HasField("block_hash_bytes")
            else msg.updated.block_hash
        )
        for field in ("cache_level", "priority"):
            data[field] = None
            if msg.updated.HasField(field):
                diff = getattr(msg.updated, field)
                data[field] = {
                    "type": "event_diff",
                    "old_value": diff.old_value,
                    "new_value": diff.new_value,
                }
    row = {"event_id": msg.event_id, "window_size": msg.window_size, "data": data}
    for field, key in (
        ("layer_group", "layer_group_id"),
        ("dp_rank", "attention_dp_rank"),
        ("hash_algo", "hash_algo"),
    ):
        if msg.HasField(field):
            row[key] = getattr(msg, field)
    return row
