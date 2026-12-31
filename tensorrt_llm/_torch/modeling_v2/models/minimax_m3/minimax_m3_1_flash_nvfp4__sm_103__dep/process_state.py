# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The process-wide values a construction of this ModelCore sets, read before it starts so that a construction that
raises can put them back.

Each area's `process_state()` names the (holder, attribute) pairs its `prepare` and `install` set: module globals and
class attributes of this ModelCore's own modules and of the shared modules it installs overrides into. `Snapshot`
reads them; `Snapshot.restore` writes the values back. A list, dict or set keeps its identity and gets its contents
back, because its module reads and fills it in place.
"""

from __future__ import annotations

import copy
from typing import Iterable, List, Optional, Tuple

#: (holder, attribute name): a module or class and one of its attributes.
Slot = Tuple[object, str]


class Snapshot:
    """The values of `slots` when the snapshot is taken."""

    def __init__(self, slots: Iterable[Slot]):
        self._saved: List[Tuple[object, str, object, Optional[object]]] = []
        for holder, name in slots:
            value = getattr(holder, name)
            contents = copy.copy(value) if isinstance(value, (list, dict, set)) else None
            self._saved.append((holder, name, value, contents))

    def restore(self) -> None:
        """Give every slot back the value it had when the snapshot was taken."""
        for holder, name, value, contents in reversed(self._saved):
            if contents is not None:
                value.clear()
                if isinstance(value, list):
                    value.extend(contents)
                else:
                    value.update(contents)
            setattr(holder, name, value)
