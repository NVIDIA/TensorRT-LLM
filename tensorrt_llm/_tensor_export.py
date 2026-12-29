# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot native tensor export identity. This module needs neither torch nor protobuf."""

from collections.abc import Mapping


def cpu_export_id(handle: Mapping) -> str | None:
    """Read the transport ID, including the reserved property from earlier senders."""
    value = handle.get("trtllm_export_id")
    if value is None and isinstance(metadata := handle.get("metadata"), Mapping):
        value = metadata.get("trtllm_export_id")
    return value if isinstance(value, str) and value else None


def native_export_key(handle: object) -> tuple:
    """Identify the reference to consume, independent of model layout.

    Legacy CPU producers must transfer at most one untagged reference per storage.
    For ambiguous copies, cleanup can safely decrement that reference only once.
    """
    if isinstance(handle, Mapping):
        if handle.get("method_key") == 2:
            export_id = cpu_export_id(handle)
            if export_id is not None:
                return ("cpu", export_id)
            manager, storage = handle.get("manager_handle"), handle.get("storage_handle")
            if isinstance(manager, str) and isinstance(storage, str):
                return ("untagged_cpu", manager, storage)
        if (
            isinstance(handle.get("ref_counter_handle"), str)
            and isinstance(handle.get("ref_counter_offset"), int)
            and isinstance(handle.get("storage_handle"), str)
        ):
            return (
                "cuda",
                handle["storage_handle"],
                handle["ref_counter_handle"],
                handle["ref_counter_offset"],
            )
        if isinstance(handle.get("local_token"), int) and isinstance(
            handle.get("producer_pid"), int
        ):
            return ("local", handle["producer_pid"], handle["local_token"])
    return ("object", id(handle))
