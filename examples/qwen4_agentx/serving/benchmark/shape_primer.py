# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print synthetic shape plans. --send targets one explicitly designated, local unscored service."""

import argparse
import json
import os
import urllib.request
from pathlib import Path

REPS = (111, 112, 63, 64, 24, 16, 15, 32, 144, 151, 8, 4, 1, 2)
# Synthetic generator constants, not prompts recovered from request exports.
LEADS = "Garden Window River Pencil Winter Spring Camera Market Table Forest Yellow Green Music Glass".split()
UNIT = " A notebook lists a table, a garden and a window. "


def tokens(tok, row, separate_prefix):
    unit = tok.encode(UNIT, add_special_tokens=False)
    leads = [tok.encode(w, add_special_tokens=False) for w in LEADS] if separate_prefix else []
    specials = set(tok.all_special_ids)
    if (
        len(unit) <= 4
        or specials.intersection(unit)
        or any(not z or specials.intersection(z) for z in leads)
    ):
        raise ValueError("Incompatible tokenizer.")
    if leads and len({z[0] for z in leads}) != len(REPS):
        raise ValueError("Synthetic requests would share a first token.")
    prefix = leads[REPS.index(row)] if leads else []
    n = 8194 + row
    return (prefix + unit * (1 + n // len(unit)))[:n]


def send(port, model, ids):
    payload = dict(
        model=model,
        prompt=ids,
        max_tokens=8,
        temperature=0,
        seed=42,
        ignore_eos=True,
        add_special_tokens=False,
        detokenize=False,
        stream=False,
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *unused):
            raise ValueError("Primer endpoint redirected.")

    with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(
        req, timeout=140
    ) as response:
        raw = response.read(1048577)
        if response.status != 200 or len(raw) > 1048576:
            raise ValueError("Incomplete synthetic response.")
    v = json.loads(raw)
    choices = v["choices"]
    u = v["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if (
        v.get("error")
        or len(choices) != 1
        or choices[0].get("finish_reason") != "length"
        or not isinstance(choices[0].get("token_ids"), list)
        or len(choices[0]["token_ids"]) != 8
        or any(type(i) is not int or i < 0 for i in choices[0]["token_ids"])
        or (u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens"))
        != (len(ids), 8, len(ids) + 8)
        or cached not in (None, 0)
    ):
        raise ValueError("Unexpected synthetic response or reused prefix.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["row-classes", "four-single", "paired"])
    p.add_argument("--row", type=int)
    p.add_argument("--send", action="store_true")
    p.add_argument("--model")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--primer-port", type=int)
    a = p.parse_args()
    rows = (
        REPS
        if a.family == "row-classes"
        else (24, 16, 64, 112)
        if a.family == "four-single"
        else (24, 16)
    )
    if a.row is not None and a.row not in rows:
        p.error("Row does not belong to this primer family.")
    chosen = (a.row,) if a.row is not None else rows
    if not a.send:
        print(
            json.dumps(
                [
                    {
                        "row": r,
                        "input_length": 8194 + r,
                        "output_length": 8,
                        "expect_context_chunks": [8192, r, 2],
                    }
                    for r in chosen
                ]
            )
        )
        return
    if (
        not a.model
        or a.row is None
        or os.environ.get("AGENTX_UNSCORED_PRIMER") != "1"
        or "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" in os.environ
        or not a.tokenizer
        or not a.tokenizer.is_dir()
        or a.primer_port is None
        or not 1 <= a.primer_port <= 65535
    ):
        p.error(
            "Sending requires one row, model, local tokenizer, primer port and an unforced client "
            "explicitly marked AGENTX_UNSCORED_PRIMER=1."
        )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(a.tokenizer), local_files_only=True, trust_remote_code=True
    )
    send(a.primer_port, a.model, tokens(tok, a.row, a.family == "row-classes"))
    print(
        "Synthetic request verified. Check the worker launch and restored compiler groups separately."
    )


if __name__ == "__main__":
    main()
