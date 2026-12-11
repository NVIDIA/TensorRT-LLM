# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module-level helpers shared by the KV round trip context and generation cores: logging, the null wire, the small
record types of the context core, and the shutdown wait constants."""

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .records import AwayRecord

GPU_LEVEL = 0

# Shutdown waits: past the write window W, a writer issues nothing more, so W + this margin bounds the wait for
# the returns still in flight (context orphans, generation flows); the poll period of that wait.
EXIT_WAIT_MARGIN_S = 1.0
EXIT_POLL_S = 0.01


def _log(msg: str) -> None:
    from tensorrt_llm import logger

    logger.info(msg)


def _log_error(msg: str) -> None:
    from tensorrt_llm import logger

    logger.error(msg)


def _debug(msg: str) -> None:
    from tensorrt_llm import logger

    logger.debug(msg)


def _debug_logging() -> bool:
    """Whether the TensorRT-LLM logger writes debug lines (False where it cannot be imported: the CPU tests
    load this package on its own)."""
    try:
        from tensorrt_llm import logger
    except (ImportError, OSError):
        return False
    return logger.is_debug_enabled()


class _NullWire:
    """Wire of a core that never sends core messages (single-process tests without a peer)."""

    def gen_to_ctx(self, peer: Any, msg_type: bytes, payload: bytes) -> None:
        pass

    def ctx_to_gen(self, endpoint: str, msg_type: bytes, payload: bytes) -> None:
        pass


@dataclasses.dataclass
class _Hold:
    kind: str  # "return": the request waits for the record's return
    rid: int  # the away record the request waits for
    start: int  # iteration
    bound: int  # iterations


@dataclasses.dataclass
class _Orphan:
    """What a dropped record left behind while the transport may still copy for it: the destination it had
    handed out (None once reported or released) and the fences still owed to generation ranks."""

    rec: AwayRecord
    dest: Any
    fences: List[Tuple[int, str]]
    t_start: float
    withhold_fences: bool = False
    # Clock time after which no writer of the destination can store into it any more (the record's last view
    # plus ``KvRoundTripConfig.reuse_after_s``): the destination goes back then even without the transport's report.
    t_bound: float = 0.0


def _empty_pp_report() -> Dict[str, Any]:
    return {"released": {}, "terminal": {}}


def _handle_state(handle: Any) -> int:
    """ChainAwayHandle.state as an int (0 planned, 1 away, 2 landed, 3 dropped, 4 released)."""
    state = handle.state
    return int(getattr(state, "value", state))


def _ordinals(values: Iterable[int]) -> np.ndarray:
    return np.asarray(sorted(set(int(v) for v in values)), dtype=np.int64)


def _min_end(a: Optional[int], b: Optional[int]) -> Optional[int]:
    """The lower of two attached-end bounds, either of which may be None (no bound)."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)
