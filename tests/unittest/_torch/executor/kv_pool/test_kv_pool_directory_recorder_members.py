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
"""kv_pool/directory.py's recorder in gzip members (`_Recorder` member_s, RECORD_MEMBER_S = 30 s by default,
TRTLLM_KV_POOL_DIR_RECORD_MEMBER_S): a recording used to be cut short when its directory was
killed at the job's end. Now the header is a member of its own, then one member every member_s of the
writer's clock, each compressed in memory and appended whole:

- a closed recording: several members, gzip -t passes, `read_recording` reads every record and the end record;
- a writer killed (SIGKILL) between two appends: gzip -t passes, the reader reads every whole member and ends in
  EOFError -- no end record, at most member_s seconds missing;
- a last member cut short: the reader reads the whole members before it and ends in EOFError naming the cut;
- SIGTERM (the server's path: KeyboardInterrupt, then close): the end record and the last member written;
- member_s 0: one member, as before."""

__extra_import_path__ = ["."]

import gzip
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import pytest
from directory_fakes import kd

pytestmark = pytest.mark.cpu_only

DIRPY = os.path.abspath(kd.__file__)


def gzip_t(path: str) -> bool:
    """gzip -t (the gzip tool when there is one, else the gzip module over every member)."""
    exe = shutil.which("gzip")
    if exe:
        return subprocess.run([exe, "-t", path], capture_output=True).returncode == 0
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (EOFError, OSError):
        return False


def read_all(path: str):
    """(records, the EOFError's text or None)."""
    out, err = [], None
    it = kd.read_recording(path)
    while True:
        try:
            out.append(next(it))
        except StopIteration:
            break
        except EOFError as exc:
            err = str(exc)
            break
    return out, err


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def drain(rec, n: int):
    """Wait until the writer wrote `n` records (header included)."""
    t0 = time.time()
    while rec.counts["records"] < n:
        assert time.time() - t0 < 10, rec.counts
        time.sleep(0.001)


def test_a_closed_recording_is_several_members_gzip_t_passes_and_every_record_reads(tmp_path):
    """Member length 30 s: the header's member, then records at t = 0, 10, ... 90 s of the writer's clock -- a member
    each 30 s -- and the last member at close: gzip -t passes; header, ten ticks and the end record read back."""
    clk, path = Clock(), str(tmp_path / "rec.gz")
    rec = kd._Recorder(path, {"fingerprint": "fp"}, member_s=30.0, clock=clk)
    for i in range(10):
        clk.t = 10.0 * i
        rec.put({"k": "tick", "t": float(i), "w": float(i), "d": None}, b"p" * i)
        drain(rec, i + 2)
    rec.close()
    assert rec.counts["members"] >= 4 and gzip_t(path)
    got, err = read_all(path)
    assert err is None and [r["k"] for r, _ in got] == ["header"] + ["tick"] * 10 + ["end"]
    assert got[0][0]["member_s"] == 30.0 and [p for _, p in got[1:11]] == [
        b"p" * i for i in range(10)
    ]


def test_one_member_with_member_s_0_as_before(tmp_path):
    path = str(tmp_path / "rec.gz")
    rec = kd._Recorder(path, {"fingerprint": "fp"}, member_s=0.0)
    for i in range(5):
        rec.put({"k": "tick", "t": float(i), "w": float(i), "d": None}, b"")
    rec.close()
    assert rec.counts["members"] == 1 and gzip_t(path)
    got, err = read_all(path)
    assert err is None and len(got) == 7 and got[0][0]["member_s"] == 0.0


def test_a_cut_last_member_reads_the_whole_members_before_it_and_says_so(tmp_path):
    """The same closed recording less its last 5 bytes (a writer killed while appending its last member): gzip -t
    fails, the reader yields the records of the whole members only and ends in EOFError naming the cut."""
    clk, path = Clock(), str(tmp_path / "rec.gz")
    rec = kd._Recorder(path, {"fingerprint": "fp"}, member_s=30.0, clock=clk)
    for i in range(10):
        clk.t = 10.0 * i
        rec.put({"k": "tick", "t": float(i), "w": float(i), "d": None}, b"")
        drain(rec, i + 2)
    rec.close()
    whole, _ = read_all(path)
    with open(path, "rb") as f:
        data = f.read()
    cut = str(tmp_path / "cut.gz")
    with open(cut, "wb") as f:
        f.write(data[:-5])
    assert not gzip_t(cut)
    got, err = read_all(cut)
    assert err is not None and "cut short" in err
    assert 1 <= len(got) < len(whole) and got == whole[: len(got)] and got[-1][0]["k"] != "end"


CHILD = textwrap.dedent("""
    import importlib.util, signal, sys, time
    spec = importlib.util.spec_from_file_location("kvd_child", sys.argv[1])
    kd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kd)

    def term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, term)
    rec = kd._Recorder(sys.argv[2], {"fingerprint": "fp"}, member_s=0.2)
    i = 0
    try:
        while True:
            rec.put({"k": "tick", "t": float(i), "w": float(i), "d": None}, b"x" * 64)
            i += 1
            if i == 50:
                print("ready", flush=True)
            time.sleep(0.004)
    except KeyboardInterrupt:
        pass
    finally:
        rec.close()
""")


def run_child(tmp_path, sig) -> str:
    path = str(tmp_path / "child.gz")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, DIRPY, path], stdout=subprocess.PIPE, env=env
    )
    assert child.stdout.readline().strip() == b"ready"
    time.sleep(1.0)  # (several members of 0.2 s)
    os.kill(child.pid, sig)
    child.wait(30)
    return path


def test_a_writer_killed_between_members_leaves_whole_members_and_the_reader_says_what_is_missing(
    tmp_path,
):
    """SIGKILL (no close): gzip -t passes -- only whole members were ever appended; the reader reads them all and ends
    in EOFError: no end record, at most 0.2 s after the last record missing."""
    path = run_child(tmp_path, signal.SIGKILL)
    assert gzip_t(path)
    got, err = read_all(path)
    assert err is not None and "no end record" in err and "at most 0.2 s" in err
    assert (
        got[0][0]["k"] == "header" and len(got) > 50 and all(r["k"] == "tick" for r, _ in got[1:])
    )


def test_sigterm_writes_the_end_record_and_the_last_member(tmp_path):
    """SIGTERM (the server's path: KeyboardInterrupt, then close): gzip -t passes, the reader ends at the end record."""
    path = run_child(tmp_path, signal.SIGTERM)
    assert gzip_t(path)
    got, err = read_all(path)
    assert err is None and got[-1][0]["k"] == "end" and len(got) > 50
