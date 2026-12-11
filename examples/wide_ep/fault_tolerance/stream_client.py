# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming OpenAI benchmark client that records per-chunk arrival times and SSE errors.

Wraps ``tensorrt_llm.serve.scripts.benchmark_serving`` with a strict SSE request
handler. Standard benchmark request handlers skip SSE error events that lack a
``choices`` field and stop at the first ``[DONE]`` sentinel, which can mask a
stream terminated by an error as a short success. This wrapper parses every SSE
event to end-of-stream and marks a request failed on any non-200 HTTP status,
SSE error payload, client exception, or missing ``[DONE]`` sentinel.

Usage:
    python3 stream_client.py OUT.jsonl <benchmark_serving args...>

Optional environment variables:
    FT_BENCH_LOAD_START  Path where the wall-clock timestamp of the first
                         dispatched request is written atomically.

Each line of ``OUT.jsonl`` is a JSON object with:
    ep          Endpoint kind (``completions`` or ``chat``)
    start, end  Wall-clock timestamps (seconds)
    ttft        Time to first token (seconds)
    exp, tok    Requested vs. reported ``usage.completion_tokens``
    chunks      Number of received token chunks
    ct          Chunk arrival offsets in milliseconds after ``start``
    ts          ``{wall_second: chunk_count}`` histogram
    status      HTTP status code (or ``None`` on transport error)
    errors      SSE error objects received
    done        Number of ``[DONE]`` sentinels seen
    after_done  Events received after the first ``[DONE]``
    exc         Formatted exception string if raised
    ok          Boolean overall request success
"""

import json
import os
import runpy
import sys
import threading
import time
import traceback

import aiohttp

from tensorrt_llm.serve.scripts import backend_request_func as brf

_OUT_PATH = sys.argv.pop(1)
_OUT_FILE = open(_OUT_PATH, "w", encoding="utf-8")
_LOCK = threading.Lock()
_LOAD_START_PATH = os.environ.get("FT_BENCH_LOAD_START") or os.environ.get("STRESS_LOAD_START")
_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)


def _record(row: dict) -> None:
    with _LOCK:
        _OUT_FILE.write(json.dumps(row, separators=(",", ":")) + "\n")
        _OUT_FILE.flush()


async def _iter_sse_events(content):
    """Yield every SSE ``data:`` payload until end-of-stream (including ``[DONE]``)."""
    buf = b""
    async for chunk in content.iter_any():
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            text = line.decode("utf-8", errors="replace").strip()
            if text.startswith("data:"):
                yield text[5:].strip()


async def recorded_request(
    request_func_input,
    streaming=True,
    pbar=None,
    session=None,
    chat=False,
):
    global _LOAD_START_PATH
    if _LOAD_START_PATH:
        tmp_path = _LOAD_START_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as mark:
            mark.write(f"{time.time():.3f}\n")
        os.replace(tmp_path, _LOAD_START_PATH)
        _LOAD_START_PATH = None

    inp = request_func_input
    payload = {
        "model": inp.model_name or inp.model,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if chat:
        payload.update(messages=[], max_completion_tokens=inp.output_len)
        if isinstance(inp.prompt, list):
            payload["prompt_token_ids"] = inp.prompt
        else:
            payload["messages"].append({"role": "user", "content": inp.prompt})
    else:
        payload.update(prompt=inp.prompt, max_tokens=inp.output_len)
    if inp.ignore_eos:
        payload["ignore_eos"] = True
    if inp.extra_body:
        payload.update(inp.extra_body)

    output = brf.RequestFuncOutput(prompt_len=inp.prompt_len)
    row = {
        "ep": "chat" if chat else "completions",
        "start": time.time(),
        "ttft": None,
        "exp": inp.output_len,
        "tok": None,
        "chunks": 0,
        "status": None,
        "retry_after": None,
        "body": None,
        "errors": [],
        "done": 0,
        "after_done": 0,
        "exc": None,
        "ts": {},
        "ct": [],
        "ok": False,
    }
    st = last = time.perf_counter()
    text = []
    own_session = session is None
    session = session or aiohttp.ClientSession(
        trust_env=True,
        timeout=_TIMEOUT,
        connector=aiohttp.TCPConnector(limit=0, limit_per_host=0),
    )
    try:
        async with session.post(
            inp.api_url,
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as response:
            row["status"] = response.status
            row["retry_after"] = response.headers.get("Retry-After")
            if response.status != 200:
                row["body"] = (await response.text())[:300]
            else:
                async for data in _iter_sse_events(response.content):
                    now = time.perf_counter()
                    if row["done"]:
                        row["after_done"] += 1
                    if data == "[DONE]":
                        row["done"] += 1
                        continue
                    try:
                        event = json.loads(data)
                    except ValueError:
                        row["errors"].append({"unparsed": data[:300]})
                        continue
                    if "error" in event:
                        row["errors"].append(event["error"])
                    elif event.get("choices"):
                        choice = event["choices"][0]
                        piece = (
                            choice.get("delta", {}).get("content") if chat else choice.get("text")
                        )
                        text.append(piece or "")
                        if row["chunks"] == 0:
                            output.ttft = row["ttft"] = now - st
                        else:
                            output.itl.append(now - last)
                        last = now
                        row["chunks"] += 1
                        row["ct"].append(round((time.time() - row["start"]) * 1e3))
                        second = str(int(time.time()))
                        row["ts"][second] = row["ts"].get(second, 0) + 1
                    if event.get("usage"):
                        row["tok"] = event["usage"].get("completion_tokens")
    except Exception as error:  # Record client-observed transport errors as failed rows.
        row["exc"] = "".join(traceback.format_exception_only(type(error), error)).strip()[:300]
        output.exception_type = type(error).__name__
    finally:
        if own_session:
            await session.close()

    row["end"] = time.time()
    output.generated_text = "".join(text)
    output.latency = last - st
    output.output_tokens = row["tok"] or 0
    problems = (
        ([f"HTTP {row['status']}"] if row["status"] not in (None, 200) else [])
        + [f"SSE_ERROR {e.get('code')}: {str(e.get('message'))[:200]}" for e in row["errors"]]
        + ([row["exc"]] if row["exc"] else [])
        + (["no [DONE]"] if row["status"] == 200 and not row["done"] and not row["exc"] else [])
    )
    output.success = not problems and row["chunks"] > 0
    output.error = "; ".join(problems) or ("" if output.success else "no token")
    row["ok"] = output.success
    _record(row)
    if pbar:
        pbar.update(1)
    return output


async def _recorded_chat(request_func_input, streaming=True, pbar=None, session=None):
    return await recorded_request(request_func_input, streaming, pbar, session, chat=True)


brf.ASYNC_REQUEST_FUNCS["openai"] = recorded_request
brf.ASYNC_REQUEST_FUNCS["openai-chat"] = _recorded_chat
runpy.run_module(
    "tensorrt_llm.serve.scripts.benchmark_serving", run_name="__main__", alter_sys=True
)
