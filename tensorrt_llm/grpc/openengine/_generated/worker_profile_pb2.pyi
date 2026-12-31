# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class GetWorkerProfileRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ExecutionProfile(_message.Message):
    __slots__ = ("name", "role", "enable_attention_dp", "max_batch_size", "max_num_tokens")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    ENABLE_ATTENTION_DP_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_FIELD_NUMBER: _ClassVar[int]
    name: str
    role: str
    enable_attention_dp: bool
    max_batch_size: int
    max_num_tokens: int
    def __init__(self, name: _Optional[str] = ..., role: _Optional[str] = ..., enable_attention_dp: bool = ..., max_batch_size: _Optional[int] = ..., max_num_tokens: _Optional[int] = ...) -> None: ...

class WorkerProfile(_message.Message):
    __slots__ = ("worker_id", "profile_epoch", "active_profile", "state", "role", "enable_attention_dp", "data_parallel_size", "profiles")
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    PROFILE_EPOCH_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_PROFILE_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    ENABLE_ATTENTION_DP_FIELD_NUMBER: _ClassVar[int]
    DATA_PARALLEL_SIZE_FIELD_NUMBER: _ClassVar[int]
    PROFILES_FIELD_NUMBER: _ClassVar[int]
    worker_id: str
    profile_epoch: int
    active_profile: str
    state: str
    role: str
    enable_attention_dp: bool
    data_parallel_size: int
    profiles: _containers.RepeatedCompositeFieldContainer[ExecutionProfile]
    def __init__(self, worker_id: _Optional[str] = ..., profile_epoch: _Optional[int] = ..., active_profile: _Optional[str] = ..., state: _Optional[str] = ..., role: _Optional[str] = ..., enable_attention_dp: bool = ..., data_parallel_size: _Optional[int] = ..., profiles: _Optional[_Iterable[_Union[ExecutionProfile, _Mapping]]] = ...) -> None: ...

class SwitchWorkerProfileRequest(_message.Message):
    __slots__ = ("worker_id", "expected_epoch", "operation_id", "target_profile")
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_EPOCH_FIELD_NUMBER: _ClassVar[int]
    OPERATION_ID_FIELD_NUMBER: _ClassVar[int]
    TARGET_PROFILE_FIELD_NUMBER: _ClassVar[int]
    worker_id: str
    expected_epoch: int
    operation_id: str
    target_profile: str
    def __init__(self, worker_id: _Optional[str] = ..., expected_epoch: _Optional[int] = ..., operation_id: _Optional[str] = ..., target_profile: _Optional[str] = ...) -> None: ...

class RankReceipt(_message.Message):
    __slots__ = ("rank", "epoch", "profile_name", "role", "enable_attention_dp", "attention_dp_rank", "attention_tp")
    RANK_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    PROFILE_NAME_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    ENABLE_ATTENTION_DP_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_TP_FIELD_NUMBER: _ClassVar[int]
    rank: int
    epoch: int
    profile_name: str
    role: str
    enable_attention_dp: bool
    attention_dp_rank: int
    attention_tp: int
    def __init__(self, rank: _Optional[int] = ..., epoch: _Optional[int] = ..., profile_name: _Optional[str] = ..., role: _Optional[str] = ..., enable_attention_dp: bool = ..., attention_dp_rank: _Optional[int] = ..., attention_tp: _Optional[int] = ...) -> None: ...

class SwitchWorkerProfileResponse(_message.Message):
    __slots__ = ("operation_id", "worker", "receipts")
    OPERATION_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_FIELD_NUMBER: _ClassVar[int]
    RECEIPTS_FIELD_NUMBER: _ClassVar[int]
    operation_id: str
    worker: WorkerProfile
    receipts: _containers.RepeatedCompositeFieldContainer[RankReceipt]
    def __init__(self, operation_id: _Optional[str] = ..., worker: _Optional[_Union[WorkerProfile, _Mapping]] = ..., receipts: _Optional[_Iterable[_Union[RankReceipt, _Mapping]]] = ...) -> None: ...
