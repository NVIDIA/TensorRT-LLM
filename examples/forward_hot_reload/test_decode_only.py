# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only protocol tests: python -m unittest discover -s examples/forward_hot_reload."""

import hashlib
import unittest
from unittest.mock import Mock

from decode_only import reload_decode


class DecodeOnlyTest(unittest.TestCase):

    def setUp(self):
        self.ingress = Mock()
        self.events = []
        self.ingress.quiesce.side_effect = lambda: self.events.append("drain")
        self.ingress.resume.side_effect = lambda: self.events.append("resume")
        self.version = "baseline"
        self.fault = None

    def rpc(self, method, **kwargs):
        action = method.removeprefix("forward_hot_reload_")
        self.events.append(action)
        if action == "hold":
            self.tx = kwargs["operation_id"]
        elif action == "fence":
            self.assertEqual(kwargs["expected_transaction_id"], self.tx)
            return
        else:
            self.assertEqual(kwargs["transaction_id"], self.tx)
        if action == "install":
            self.version = hashlib.sha256(kwargs["source"]).hexdigest()
            self.assertEqual(kwargs["sha256"], self.version)
        elif action == "restore":
            self.version = "baseline"
        elif action == "release":
            self.assertEqual(kwargs["expected_version"], self.version)
        reply = dict(transaction_id=self.tx,
                     state="READY" if action == "release" else "HELD",
                     active_version=self.version,
                     ranks=[dict(state="READY", active_version=self.version) for _ in range(2)])
        if action == self.fault:
            if action == "install":
                reply["ranks"].pop()
            else:
                reply["transaction_id"] = "stale"
        return reply

    def test_install_and_restore(self):
        source = b"candidate"
        digest = reload_decode(self.rpc, self.ingress, world_size=2, source=source)
        self.assertEqual(digest, hashlib.sha256(source).hexdigest())
        tx = self.tx
        self.assertEqual(reload_decode(self.rpc, self.ingress, world_size=2), "baseline")
        self.assertNotEqual(self.tx, tx)
        self.assertEqual(self.events, [
            "drain", "hold", "install", "release", "resume",
            "drain", "hold", "restore", "release", "resume"
        ])

    def test_failed_consensus_and_stale_ack_keep_ingress_closed(self):
        for action in ("hold", "install", "release"):
            with self.subTest(action=action):
                self.events.clear()
                self.fault = action
                with self.assertRaises(RuntimeError):
                    reload_decode(self.rpc, self.ingress, world_size=2, source=b"candidate")
                self.assertEqual(self.events[-2:], [action, "fence"])
                self.ingress.resume.assert_not_called()

    def test_failed_drain_never_contacts_decode(self):
        self.ingress.quiesce.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            reload_decode(self.rpc, self.ingress, world_size=2)
        self.assertEqual(self.events, [])
        self.ingress.resume.assert_not_called()
