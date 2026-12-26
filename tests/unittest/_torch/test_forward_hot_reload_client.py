# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone client tests: python3.11 this_file.py."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import pytest
except ModuleNotFoundError:
    pass
else:
    pytestmark = pytest.mark.cpu_only

PATH = Path(__file__).resolve().parents[3] / "examples/forward_hot_reload/client.py"


class ClientTests(unittest.TestCase):
    def test_command_shape_and_private_connection_export(self):
        spec = importlib.util.spec_from_file_location("reload_client", PATH)
        client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        with tempfile.TemporaryDirectory() as directory:
            source = b"def forward(core, x):\n    return x + 1\n"
            path = Path(directory) / "candidate.py"
            path.write_bytes(source)
            self.assertEqual(
                client.build_command("install", path, "trial-7"),
                (
                    "forward_hot_reload_install",
                    dict(
                        source=source,
                        sha256=hashlib.sha256(source).hexdigest(),
                        operation_id="trial-7",
                    ),
                ),
            )
            self.assertEqual(
                client.build_command("restore", None, "trial-8"),
                ("forward_hot_reload_restore", {"operation_id": "trial-8"}),
            )
            self.assertEqual(
                client.build_command("status", None, None), ("forward_hot_reload_status", {})
            )
            executor = SimpleNamespace(rpc_addr="ipc:///tmp/reload.sock", hmac_key=bytes(range(32)))
            connection = Path(directory) / "connection.json"
            client.export_connection(SimpleNamespace(_executor=executor), connection)
            self.assertEqual(os.stat(connection).st_mode & 0o777, 0o600)
            self.assertEqual(
                json.loads(connection.read_text()),
                {"address": executor.rpc_addr, "hmac_key_hex": executor.hmac_key.hex()},
            )
            with self.assertRaises(FileExistsError):
                client.export_connection(SimpleNamespace(_executor=executor), connection)


if __name__ == "__main__":
    unittest.main()
