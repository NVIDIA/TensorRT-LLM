# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stdlib-only stage archive extractor, retry deduplicator, and per-attempt completeness gate."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
import zlib
from typing import IO, Any

from cbts.coverage.collection.native_runtime import is_native_cbts_stage

_RETRY_TAG_RE = re.compile(
    r"^(?P<base>.+?)"
    r"(?P<tag>(?:-node-policy-launch-\d+)?(?:-pod-(?P<pod>\d+))?(?:-(?:attempt-|post)(?P<att>\d+))?)$"
)


def split_stage_and_tag(stem: str) -> tuple[str, str, int, int]:
    """Split an archive stem into `(base_stage, retry_tag, pod_num, attempt_num)`."""
    m = _RETRY_TAG_RE.match(stem)
    if m and m.group("tag"):
        return (
            m.group("base"),
            m.group("tag"),
            int(m.group("pod") or 1),
            int(m.group("att") or 1),
        )
    return stem, "", 1, 1


def strip_retry_tag(tail: str, archive_tag: str) -> str:
    if archive_tag and tail.endswith(archive_tag):
        return tail[: -len(archive_tag)]
    m = _RETRY_TAG_RE.match(tail)
    if m and m.group("tag"):
        return m.group("base")
    return tail


def _safe_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text).strip("._") or "item"


def _is_expected_cov_stage(stage_name: str) -> bool:
    return bool(stage_name.removesuffix("-cbts")) and is_native_cbts_stage(stage_name)


def _stream_to_file_and_hash(src_fobj: IO[bytes], dst_path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with dst_path.open("wb") as out_f:
        while chunk := src_fobj.read(65536):
            h.update(chunk)
            out_f.write(chunk)
    return h.hexdigest()


def _is_cov_entry(nm: str) -> bool:
    return (
        (nm.startswith(".cbtsroster.") and nm.endswith(".pending"))
        or (nm.startswith(".cbtscov.") and nm.endswith(".sqlite"))
        or (nm.startswith(".cbtsnative.") and nm.endswith(".spool"))
    )


def _is_junit_report_name(nm: str) -> bool:
    return (nm.startswith("results") or nm.startswith("superseded-results")) and nm.endswith(".xml")


def _junit_has_executed_cases(fobj: IO[bytes]) -> bool:
    try:
        root = ET.parse(fobj).getroot()
    except Exception:
        return False
    for tc in root.iter("testcase"):
        if tc.find("skipped") is None:
            return True
    return False


class _TarStreamRecorder:
    """Wrap an uncompressed tar byte stream to verify two 512-byte zero EOF blocks."""

    def __init__(self, inner: IO[bytes]) -> None:
        self._inner = inner
        self.total_bytes = 0
        self._zero_run_blocks = 0
        self._rem = bytearray()

    def read(self, size: int = -1) -> bytes:
        data = self._inner.read(size)
        if data:
            self.total_bytes += len(data)
            self._rem.extend(data)
            full_n = (len(self._rem) // 512) * 512
            for off in range(0, full_n, 512):
                blk = self._rem[off : off + 512]
                if not any(blk):
                    self._zero_run_blocks += 1
                else:
                    self._zero_run_blocks = 0
            if full_n:
                del self._rem[:full_n]
        return data

    def has_two_zero_blocks_at(self, next_hdr_offset: int) -> bool:
        return (
            not self._rem
            and (self.total_bytes % 512) == 0
            and self.total_bytes >= next_hdr_offset + 1024
            and (self.total_bytes - self._zero_run_blocks * 512) <= next_hdr_offset
        )

    def drain_to_eof(self) -> None:
        while self.read(65536):
            pass


def extract_coverage_inputs(
    search_dir: str | os.PathLike[str] = ".",
    out_dir: str | os.PathLike[str] = "cov",
) -> dict[str, Any]:
    """Extract & deduplicate CBTS coverage inputs into a new or empty `out_dir`."""
    src_root = pathlib.Path(search_dir)
    cov_dir = pathlib.Path(out_dir)
    cov_dir.mkdir(parents=True, exist_ok=True)
    if any(cov_dir.iterdir()):
        raise ValueError(f"--out-dir must be empty or non-existent: {cov_dir}")

    seen_by_stage: dict[tuple[str, str], set[tuple[str, str]]] = {}
    counts: dict[str, Any] = {
        "sqlite_count": 0,
        "spool_count": 0,
        "dedup_skipped": 0,
        "incomplete_attempt_stages": [],
    }
    incomplete_stages: set[str] = set()

    def _commit_cov_item(
        staged_path: pathlib.Path,
        digest: str,
        prefix_tok: str,
        idx: int,
        bname: str,
        stage_key: str,
        tag: str,
    ) -> None:
        if bname.startswith(".cbtsroster."):
            orig_r_tail = bname[len(".cbtsroster.") : -len(".pending")]
            dst = cov_dir / f".cbtsroster.{prefix_tok}.{idx}.{_safe_token(orig_r_tail)}.pending"
            os.replace(staged_path, dst)
            return
        is_sq = bname.startswith(".cbtscov.") and bname.endswith(".sqlite")
        orig_tail = bname[9:-7] if is_sq else bname[12:-6]
        kind, pfx, ext = (
            ("sqlite", ".cbtscov", ".sqlite") if is_sq else ("spool", ".cbtsnative", ".spool")
        )
        out_path = cov_dir / f"{pfx}.{prefix_tok}.{idx}.{_safe_token(orig_tail)}{ext}"
        fp_key = (strip_retry_tag(orig_tail, tag), digest)
        stage_seen = seen_by_stage.setdefault((stage_key, kind), set())
        if fp_key in stage_seen:
            staged_path.unlink(missing_ok=True)
            counts["dedup_skipped"] += 1
        else:
            os.replace(staged_path, out_path)
            stage_seen.add(fp_key)
            counts["sqlite_count" if is_sq else "spool_count"] += 1

    def _emit_cov_entry_direct(
        fobj: IO[bytes], stem_tok: str, idx_val: int, nm: str, stage_key: str, tag_val: str
    ) -> None:
        tmp_p = cov_dir / f".tmpstage.{stem_tok}.{idx_val}"
        try:
            dg = _stream_to_file_and_hash(fobj, tmp_p)
            _commit_cov_item(tmp_p, dg, stem_tok, idx_val, nm, stage_key, tag_val)
        finally:
            tmp_p.unlink(missing_ok=True)

    archives = sorted(src_root.glob("results-*.tar.gz"))
    parsed_archives: list[tuple[str, int, int, int, str, str, pathlib.Path]] = []
    archive_stems_present: set[str] = set()
    for arc in archives:
        stem = arc.name[len("results-") : -len(".tar.gz")]
        if stem.endswith("-progress"):
            base, tag, pod_n, att_n = split_stage_and_tag(stem[: -len("-progress")])
            is_progress = 1
        else:
            base, tag, pod_n, att_n = split_stage_and_tag(stem)
            is_progress = 0
            archive_stems_present.add(stem)
        parsed_archives.append((base, pod_n, att_n, is_progress, stem, tag, arc))
    parsed_archives.sort(key=lambda item: item[:5])

    if parsed_archives:
        for base, _pod_n, att_n, is_prog, stem, tag, arc in parsed_archives:
            if is_prog and stem[: -len("-progress")] in archive_stems_present:
                continue
            safe_stem, expected_cbts_dir = _safe_token(stem), f"cbts{tag}"
            arc_cov_members = 0
            arc_has_exec_junit = False
            arc_has_superseded = False
            arc_corrupt = False
            staged_ops: list[tuple[str, pathlib.Path, str, int, str]] = []
            try:
                with arc.open("rb") as raw_fp:
                    magic = raw_fp.read(2)
                    raw_fp.seek(0)
                    inner_s: IO[bytes] = (
                        gzip.GzipFile(fileobj=raw_fp, mode="rb") if magic == b"\x1f\x8b" else raw_fp
                    )
                    try:
                        rec_stream = _TarStreamRecorder(inner_s)
                        with tarfile.open(fileobj=rec_stream, mode="r|") as tf:  # type: ignore[arg-type]
                            for idx, member in enumerate(tf):
                                tf.members.clear()
                                if not member.isfile():
                                    continue
                                parts = [
                                    p
                                    for p in member.name.replace("\\", "/").split("/")
                                    if p and p != "."
                                ]
                                if not parts or any(p == ".." for p in parts):
                                    continue
                                if any(p == "prior" or p.startswith("prior_") for p in parts[:-1]):
                                    continue
                                bname = parts[-1]
                                if not is_prog and _is_junit_report_name(bname):
                                    if bname.startswith("superseded-results"):
                                        arc_has_superseded = True
                                    if (xf := tf.extractfile(member)) is not None:
                                        j_tmp = cov_dir / f".tmpstage.{safe_stem}.j{idx}"
                                        staged_ops.append(("junit", j_tmp, "", idx, bname))
                                        _stream_to_file_and_hash(xf, j_tmp)
                                        if not arc_has_exec_junit:
                                            with j_tmp.open("rb") as jf:
                                                if _junit_has_executed_cases(jf):
                                                    arc_has_exec_junit = True
                                if not _is_cov_entry(bname):
                                    continue
                                cbts_dirs = [
                                    p for p in parts[:-1] if p == "cbts" or p.startswith("cbts-")
                                ]
                                if (
                                    tag
                                    and cbts_dirs
                                    and cbts_dirs[-1] != expected_cbts_dir
                                    and f"{base}{cbts_dirs[-1][4:]}" in archive_stems_present
                                ):
                                    counts["dedup_skipped"] += 1
                                    continue
                                if (fobj := tf.extractfile(member)) is not None:
                                    if not bname.startswith(".cbtsroster."):
                                        arc_cov_members += 1
                                    c_tmp = cov_dir / f".tmpstage.{safe_stem}.c{idx}"
                                    staged_ops.append(("cov", c_tmp, "", idx, bname))
                                    dg = _stream_to_file_and_hash(fobj, c_tmp)
                                    staged_ops[-1] = ("cov", c_tmp, dg, idx, bname)
                            next_hdr_off = tf.offset
                        rec_stream.drain_to_eof()
                        if not rec_stream.has_two_zero_blocks_at(next_hdr_off):
                            arc_corrupt = True
                    finally:
                        if inner_s is not raw_fp:
                            inner_s.close()
            except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, OSError):
                arc_corrupt = True

            if arc_corrupt:
                for _, sp_tmp, _, _, _ in staged_ops:
                    sp_tmp.unlink(missing_ok=True)
            else:
                for kind_op, sp_tmp, dg, idx, bname in staged_ops:
                    try:
                        if kind_op == "junit":
                            junit_dir = cov_dir / "junit"
                            junit_dir.mkdir(parents=True, exist_ok=True)
                            os.replace(
                                sp_tmp, junit_dir / f"{safe_stem}.{idx}.{_safe_token(bname)}"
                            )
                        else:
                            _commit_cov_item(sp_tmp, dg, safe_stem, idx, bname, base, tag)
                    finally:
                        sp_tmp.unlink(missing_ok=True)

            if _is_expected_cov_stage(base) and (
                arc_corrupt
                or is_prog
                or arc_has_superseded
                or (not is_prog and arc_has_exec_junit and arc_cov_members == 0)
            ):
                incomplete_stages.add(base)
                pend = cov_dir / f".cbtsroster.{safe_stem}.attempt{att_n}_missing_cov.pending"
                pend.write_text(
                    f"STAGE\t{base}\nINIT_TEST\t\nREASON\tattempt_missing_coverage\n",
                    encoding="utf-8",
                )
    else:
        cov_resolved, idx = cov_dir.resolve(), 0
        for root, dirs, files in os.walk(src_root):
            dirs[:] = [
                d
                for d in sorted(dirs)
                if pathlib.Path(root, d).resolve() != cov_resolved
                and d not in (".git", "llm", "cbts-graphs", "prior")
                and not d.startswith("prior_")
            ]
            rel_r = os.path.relpath(root, src_root)
            r_parts = pathlib.Path(rel_r).parts
            stage_key = _safe_token(r_parts[0]) if r_parts and r_parts[0] != "." else "root"
            for bname in sorted(files):
                if _is_junit_report_name(bname):
                    junit_dir = cov_dir / "junit"
                    junit_dir.mkdir(parents=True, exist_ok=True)
                    with pathlib.Path(root, bname).open("rb") as jf:
                        _stream_to_file_and_hash(
                            jf, junit_dir / f"{_safe_token(rel_r)}.{idx}.{_safe_token(bname)}"
                        )
                    idx += 1
                elif _is_cov_entry(bname):
                    with pathlib.Path(root, bname).open("rb") as src_f:
                        _emit_cov_entry_direct(src_f, _safe_token(rel_r), idx, bname, stage_key, "")
                    idx += 1

    counts["incomplete_attempt_stages"] = sorted(incomplete_stages)
    return counts


def _run_exec_timeout(timeout_sec: float, cmd: list[str]) -> int:
    import time

    if not cmd:
        raise ValueError("--exec-timeout requires a command after '--'")
    deadline = time.monotonic() + max(0.0, timeout_sec)
    got_sig: list[int] = []
    proc: subprocess.Popen[bytes] | None = None

    def _forward_sig(signum: int, _frame: object) -> None:
        if not got_sig:
            got_sig.append(signum)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signum)
            except ProcessLookupError:
                pass

    prev_handlers: dict[int, object] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev_handlers[sig] = signal.signal(sig, _forward_sig)
        except (OSError, ValueError):
            pass
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, start_new_session=True)
        if got_sig and proc.poll() is None:
            try:
                os.killpg(proc.pid, got_sig[0])
            except ProcessLookupError:
                pass
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return (128 + got_sig[0]) if got_sig else 124
            try:
                rc = proc.wait(timeout=min(rem, 0.2))
                return (128 + got_sig[0]) if got_sig else (128 - rc if rc < 0 else rc)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc is not None and (got_sig or proc.poll() is None):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if proc.poll() is None:
                proc.wait()
        for sig, old_h in prev_handlers.items():
            try:
                signal.signal(sig, old_h)  # type: ignore[arg-type]
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if len(raw_argv) >= 2 and raw_argv[0] == "--exec-timeout":
        t_sec = float(raw_argv[1])
        rest = raw_argv[2:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return _run_exec_timeout(t_sec, rest)
    parser = argparse.ArgumentParser(description="Extract and deduplicate CBTS coverage archives.")
    parser.add_argument("--search-dir", default=".", help="Directory containing results-*.tar.gz")
    parser.add_argument(
        "--out-dir",
        default="cov",
        help="Empty or non-existent destination directory for extracted files",
    )
    ns = parser.parse_args(raw_argv)
    res = extract_coverage_inputs(ns.search_dir, ns.out_dir)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
