# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the two endpoints' stock transfer receipts. Print counts and total bytes only, never request IDs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

EVENTS = {
    "ctx_send_ready",
    "gen_receive_start",
    "ctx_backend_complete",
    "gen_writer_result_received",
    "gen_destination_complete",
    "ctx_transfer_settled",
    "gen_transfer_settled",
}


def need(test, msg):
    if not test:
        raise ValueError(msg)


def cover(edge):
    need(set(edge) == EVENTS, "Missing edge type.")
    for tag in (
        "ctx_send_ready",
        "gen_receive_start",
        "ctx_transfer_settled",
        "gen_transfer_settled",
    ):
        need(len(edge[tag]) == 1, "Missing or duplicate single edge.")
    for role in ("ctx", "gen"):
        (row,) = edge[role + "_transfer_settled"]
        need(
            row["session_retired"] is True and row["outcome"] == "completed", "Unsettled transfer."
        )
    send = edge["ctx_backend_complete"]
    ack = edge["gen_writer_result_received"]
    done = edge["gen_destination_complete"]
    need(
        send and ack and done and all(v["outcome"] == "completed" for v in send + done),
        "Endpoint did not finish.",
    )
    need(
        all(
            v["session_found"] is True
            and v["outcome"] == "success"
            and type(v["is_last_slice"]) is bool
            for v in ack
        )
        and sum(v["is_last_slice"] for v in ack) == 1,
        "Incomplete writer acknowledgement.",
    )
    for records, k in ((send, "receiver_slice_id"), (ack, "slice_id"), (done, "slice_id")):
        need(all(type(v[k]) is int and v[k] >= 0 for v in records), "Invalid slice ID.")
    need(
        all(
            type(v["transfer_bytes"]) is int and v["transfer_bytes"] > 0
            for v in send + ack + edge["gen_receive_start"]
        ),
        "Missing positive byte count.",
    )

    def pairs(rows, key):
        return Counter((r[key], r["transfer_bytes"]) for r in rows)

    need(
        pairs(send, "receiver_slice_id") == pairs(ack, "slice_id"),
        "Sender and receiver slices disagree.",
    )
    need(
        {r["slice_id"] for r in ack} == {r["slice_id"] for r in done},
        "Missing destination completion.",
    )
    n = edge["gen_receive_start"][0]["transfer_bytes"]
    need(n == sum(r["transfer_bytes"] for r in send), "Expected and completed bytes disagree.")
    return n


def reduce(p, d, scope, expected):
    joins = defaultdict(lambda: defaultdict(list))
    marker = b"[DISAGG_TRANSFER_DIAG] "
    for role, lines in (("ctx", p), ("gen", d)):
        for line in lines:
            if marker not in line:
                continue
            row = json.loads(line.split(marker, 1)[1])
            need(not row.get("dropped_events"), "Dropped diagnostic events.")
            tag = row.get("event")
            if tag not in EVENTS:
                continue
            need(
                row.get("run_uuid") == scope
                and row.get("request_id_scope") == "run"
                and row.get("rank") == 0
                and row.get("side") == role
                and tag.startswith(role + "_"),
                "Mixed scope, rank or role.",
            )
            rid = row.get("request_id")
            need(type(rid) is int, "Unjoinable request.")
            joins[rid][tag].append(row)
            need(len(joins) <= expected, "Unexpected transfer.")
    need(expected > 0 and len(joins) == expected, "Incomplete request set.")
    return {
        "closed_handoffs": len(joins),
        "endpoint_payload_bytes": sum(cover(e) for e in joins.values()),
        "hardware_bandwidth_measured": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefill_log", type=Path)
    p.add_argument("decode_log", type=Path)
    p.add_argument("--scope", required=True)
    p.add_argument("--requests", required=True, type=int)
    a = p.parse_args()
    with a.prefill_log.open("rb") as pref, a.decode_log.open("rb") as dec:
        print(json.dumps(reduce(pref, dec, a.scope, a.requests)))


if __name__ == "__main__":
    main()
