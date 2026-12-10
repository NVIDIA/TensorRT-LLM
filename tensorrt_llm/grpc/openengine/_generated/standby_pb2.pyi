# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class StandbyAction(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STANDBY_ACTION_UNSPECIFIED: _ClassVar[StandbyAction]
    STANDBY_ACTION_BIND: _ClassVar[StandbyAction]
    STANDBY_ACTION_DRAIN: _ClassVar[StandbyAction]
    STANDBY_ACTION_SLEEP: _ClassVar[StandbyAction]
    STANDBY_ACTION_WAKE: _ClassVar[StandbyAction]
    STANDBY_ACTION_PROBE: _ClassVar[StandbyAction]
    STANDBY_ACTION_ACTIVATE: _ClassVar[StandbyAction]
    STANDBY_ACTION_CANCEL_DRAIN: _ClassVar[StandbyAction]
    STANDBY_ACTION_FINISH: _ClassVar[StandbyAction]
STANDBY_ACTION_UNSPECIFIED: StandbyAction
STANDBY_ACTION_BIND: StandbyAction
STANDBY_ACTION_DRAIN: StandbyAction
STANDBY_ACTION_SLEEP: StandbyAction
STANDBY_ACTION_WAKE: StandbyAction
STANDBY_ACTION_PROBE: StandbyAction
STANDBY_ACTION_ACTIVATE: StandbyAction
STANDBY_ACTION_CANCEL_DRAIN: StandbyAction
STANDBY_ACTION_FINISH: StandbyAction

class StandbyStatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class StandbyCommand(_message.Message):
    __slots__ = ("action", "expected_instance_id", "group_revision", "operation_id", "command_id", "tags", "timeout_seconds")
    class Tags(_message.Message):
        __slots__ = ("values",)
        VALUES_FIELD_NUMBER: _ClassVar[int]
        values: _containers.RepeatedScalarFieldContainer[str]
        def __init__(self, values: _Optional[_Iterable[str]] = ...) -> None: ...
    ACTION_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    GROUP_REVISION_FIELD_NUMBER: _ClassVar[int]
    OPERATION_ID_FIELD_NUMBER: _ClassVar[int]
    COMMAND_ID_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_SECONDS_FIELD_NUMBER: _ClassVar[int]
    action: StandbyAction
    expected_instance_id: str
    group_revision: int
    operation_id: str
    command_id: str
    tags: StandbyCommand.Tags
    timeout_seconds: float
    def __init__(self, action: _Optional[_Union[StandbyAction, str]] = ..., expected_instance_id: _Optional[str] = ..., group_revision: _Optional[int] = ..., operation_id: _Optional[str] = ..., command_id: _Optional[str] = ..., tags: _Optional[_Union[StandbyCommand.Tags, _Mapping]] = ..., timeout_seconds: _Optional[float] = ...) -> None: ...

class StandbySnapshot(_message.Message):
    __slots__ = ("instance_id", "group_revision", "operation_id", "phase", "parked_tags", "memory_state", "admission_open", "transport_ready", "probe_passed", "remaining_count", "last_error", "bound", "mutation_started", "can_cancel", "probe_required", "active_command_id", "host_backup_bytes", "disk_backup_bytes", "launch_id")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    GROUP_REVISION_FIELD_NUMBER: _ClassVar[int]
    OPERATION_ID_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    PARKED_TAGS_FIELD_NUMBER: _ClassVar[int]
    MEMORY_STATE_FIELD_NUMBER: _ClassVar[int]
    ADMISSION_OPEN_FIELD_NUMBER: _ClassVar[int]
    TRANSPORT_READY_FIELD_NUMBER: _ClassVar[int]
    PROBE_PASSED_FIELD_NUMBER: _ClassVar[int]
    REMAINING_COUNT_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_FIELD_NUMBER: _ClassVar[int]
    BOUND_FIELD_NUMBER: _ClassVar[int]
    MUTATION_STARTED_FIELD_NUMBER: _ClassVar[int]
    CAN_CANCEL_FIELD_NUMBER: _ClassVar[int]
    PROBE_REQUIRED_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_COMMAND_ID_FIELD_NUMBER: _ClassVar[int]
    HOST_BACKUP_BYTES_FIELD_NUMBER: _ClassVar[int]
    DISK_BACKUP_BYTES_FIELD_NUMBER: _ClassVar[int]
    LAUNCH_ID_FIELD_NUMBER: _ClassVar[int]
    instance_id: str
    group_revision: int
    operation_id: str
    phase: str
    parked_tags: _containers.RepeatedScalarFieldContainer[str]
    memory_state: str
    admission_open: bool
    transport_ready: bool
    probe_passed: bool
    remaining_count: int
    last_error: str
    bound: bool
    mutation_started: bool
    can_cancel: bool
    probe_required: bool
    active_command_id: str
    host_backup_bytes: int
    disk_backup_bytes: int
    launch_id: str
    def __init__(self, instance_id: _Optional[str] = ..., group_revision: _Optional[int] = ..., operation_id: _Optional[str] = ..., phase: _Optional[str] = ..., parked_tags: _Optional[_Iterable[str]] = ..., memory_state: _Optional[str] = ..., admission_open: bool = ..., transport_ready: bool = ..., probe_passed: bool = ..., remaining_count: _Optional[int] = ..., last_error: _Optional[str] = ..., bound: bool = ..., mutation_started: bool = ..., can_cancel: bool = ..., probe_required: bool = ..., active_command_id: _Optional[str] = ..., host_backup_bytes: _Optional[int] = ..., disk_backup_bytes: _Optional[int] = ..., launch_id: _Optional[str] = ...) -> None: ...
