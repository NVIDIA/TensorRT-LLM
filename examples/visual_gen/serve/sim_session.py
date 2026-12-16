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
r"""Drive a Cosmos3 Nano Sim session over the ``/v1/sessions`` WebSocket route.

The session opens from a first frame. Every round the client sends the action rows
of the next chunk of frames and receives those frames; a policy would look at them
before it picks the next rows. Here the rows come from a recorded trajectory.

Start the server with sessions switched on::

    trtllm-serve nvidia/Cosmos3-Nano-Sim-Bimanual --visual_gen_streaming \\
        --visual_gen_args ../configs/cosmos3-nano-sim-1gpu.yaml

Then::

    python sim_session.py --image first_frame.png --actions actions.json \\
        --prompt "Smooth out a messy brown shorts with both arms and spread it flat." \\
        --fps 30 --output sim_session.npy

``actions.json`` is the object ``{"action": [T, D], "domain_names": [T]}``: one row of
action values and one embodiment name per row. The frames are saved as one ``uint8``
array ``[T, H, W, 3]``.
"""

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import numpy as np
import websockets


async def _next_json(ws) -> dict:
    """The next JSON message; a server ``error`` raises."""
    message = json.loads(await ws.recv())
    if message["type"] == "error":
        raise RuntimeError(f"server error {message['code']}: {message['message']}")
    return message


async def _result_frames(ws, header: dict) -> np.ndarray:
    """The ``video`` frames ``[T, H, W, 3]`` of a ``result`` whose header was read."""
    frames = None
    for stream in header["streams"]:
        payload = await ws.recv()
        if stream["name"] == "video":
            frames = np.frombuffer(payload, dtype=stream["dtype"]).reshape(stream["shape"])[0]
    if frames is None:
        raise RuntimeError(f"result {header['sequence']} carries no video stream")
    return frames


async def run(args: argparse.Namespace) -> None:
    trajectory = json.loads(Path(args.actions).read_text())
    rows = np.asarray(trajectory["action"], dtype=np.float32)
    names = trajectory.get("domain_names")
    if isinstance(names, str) or names is None:
        names = [names] * len(rows)

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "open",
                    "prompt": args.prompt,
                    "seed": args.seed,
                    "fps": args.fps,
                    "image_reference": {
                        "content": base64.b64encode(Path(args.image).read_bytes()).decode(),
                        "format": "base64",
                    },
                    "extra_params": {"domain_name": names[0]} if names[0] else {},
                }
            )
        )
        opened_at = time.perf_counter()
        opened = await _next_json(ws)
        capabilities = opened["capabilities"]
        actions = next(i for i in capabilities["inputs"] if i["name"] == "actions")
        chunk_rows, width = actions["shape"]
        if rows.shape[1] != width:
            raise SystemExit(
                f"the session takes {width} values per action row, got {rows.shape[1]}"
            )
        print(
            f"session {opened['session_id']} opened in {time.perf_counter() - opened_at:.2f}s: "
            f"{chunk_rows} action rows per advance, length {capabilities['length']}"
        )

        # The first frame comes back before any action.
        video = [await _result_frames(ws, await _next_json(ws))]
        rounds = len(rows) // chunk_rows
        if args.max_advances is not None:
            rounds = min(rounds, args.max_advances)
        if capabilities["length"] is not None:
            rounds = min(rounds, capabilities["length"])
        domain_names = [names[0]]
        latencies = []
        for i in range(rounds):
            chunk = rows[i * chunk_rows : (i + 1) * chunk_rows]
            inputs = [{"name": "actions", "bytes": chunk.nbytes}]
            # The embodiment is a live input: one name for the chunk's rows, or one per
            # row when the chunk changes embodiment. It is sent only when it changes.
            chunk_names = names[i * chunk_rows : (i + 1) * chunk_rows]
            if len(set(chunk_names)) == 1:
                chunk_names = chunk_names[:1]
            if chunk_names != domain_names:
                domain_names = chunk_names
                inputs.append({"name": "domain_name", "value": domain_names})
            sent_at = time.perf_counter()
            await ws.send(json.dumps({"type": "submit", "inputs": inputs}))
            await ws.send(chunk.tobytes())
            message = await _next_json(ws)
            if message["type"] == "rejected":
                raise RuntimeError(
                    f"advance {i} rejected ({message['reason']}): {message['message']}"
                )
            header = await _next_json(ws)  # after ``admitted``
            if header["type"] == "done":
                raise RuntimeError(f"session ended at advance {i}: {header['error']}")
            video.append(await _result_frames(ws, header))
            latencies.append(time.perf_counter() - sent_at)
            print(
                f"advance {header['advance_index']}: {video[-1].shape[0]} frames in "
                f"{latencies[-1] * 1e3:.0f} ms ({', '.join(dict.fromkeys(domain_names))})"
            )

        await ws.send(json.dumps({"type": "close"}))
        while (await _next_json(ws))["type"] not in ("closed", "done"):
            pass

    frames = np.concatenate(video)
    np.save(args.output, frames)
    print(f"saved {frames.shape[0]} frames {frames.shape[1:]} to {args.output}")
    if latencies:
        steady = latencies[1:] or latencies
        per_advance = video[-1].shape[0]
        print(
            f"{len(latencies)} advances; mean {np.mean(steady) * 1e3:.0f} ms per advance after the "
            f"first, {per_advance / np.mean(steady):.1f} frames/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive a Cosmos3 Nano Sim session.")
    parser.add_argument("--url", default="ws://localhost:8000/v1/sessions")
    parser.add_argument("--image", required=True, help="The first frame.")
    parser.add_argument("--actions", required=True, help="JSON with 'action' and 'domain_names'.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_advances", type=int, default=None)
    parser.add_argument("--output", default="sim_session.npy")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
