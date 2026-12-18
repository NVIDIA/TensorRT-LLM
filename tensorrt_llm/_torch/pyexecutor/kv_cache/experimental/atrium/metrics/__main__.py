# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics COMMAND

  export [RUN_DIR] [--db DB] [--csv-dir DIR | --no-csv] [--strict] [--perf LOGS]
         [--client JSONL] [--client-window S] [--gpus N]                       merge a run into SQLite + CSV
  dump FILE.atm [--rows N]                                                     chunks of one process file
  bench [--n N] [--turns T]                                                    hot-path cost per call (ns)"""
import sys


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "export":
        from .export import main as m

        m(rest)
    elif cmd == "dump":
        from . import codec

        path = rest[0]
        nrows = int(rest[rest.index("--rows") + 1]) if "--rows" in rest else 0
        for kind, h, pl in codec.read_chunks(path):
            if kind == codec.KIND_META:
                print("meta", {k: v for k, v in h.items() if k not in ("schema", "env", "argv")})
            else:
                print("table", h["tb"], h["n"], "rows")
                if nrows:
                    cols = codec.decode_payload(h, pl)
                    for i in range(min(nrows, h["n"])):
                        print("   ", {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in cols.items()})
    elif cmd == "bench":
        from .bench import main as m

        m(rest)
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv[1:])
