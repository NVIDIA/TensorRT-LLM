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
"""The node agent: owns the host arena of one node and registers it with the master."""

from multiprocessing import current_process
from multiprocessing.connection import Client


class HostAgent:
    def __init__(self, address, node, nslots, where, authkey=None):
        """`where` tells movers how to reach the memory (for the mapped-file mover: the file path)."""
        if len(address) == 3:
            host, port, authkey = address
            address = (host, port)
        self.conn = Client(
            tuple(address), authkey=current_process().authkey if authkey is None else authkey
        )
        self.conn.send(("attach_host", 1, dict(node=node, nslots=nslots, where=where)))
        self.arena = self.conn.recv()[2]

    def close(self):
        self.conn.close()
