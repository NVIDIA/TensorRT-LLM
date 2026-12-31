#!/usr/bin/env python3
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
"""BOLT apply / repack (the "BOLTed build" step).

Takes a BOLT-compatible release tarball (the original, relocs-carrying
ELFs) plus a merged profile bundle (per-ELF .yaml/.fdata + manifest), runs
`llvm-bolt` on each in-scope ELF, substitutes the bolted binaries back into the
wheel AND the TensorRT-LLM/ layout, and repacks a new tarball under a bolted
TARNAME. No recompile.

Scope is defined by the bundle: an ELF is bolted iff a matching profile
(`<lib>.yaml`, falling back to `<lib>.fdata`) exists. The wheel's RECORD is
regenerated for any modified members so `pip install` stays consistent.

  apply_bolt.py --tarball TensorRT-LLM-GH200.tar.gz \
                --profiles /path/to/_merged \
                --output bolt-TensorRT-LLM-GH200.tar.gz \
                [--output-wheel published-wheel/tensorrt_llm-<ver>-<tags>.whl] \
                [--manifest manifest.json] [--strip] [--dry-run]

`--output-wheel` also copies the tarball's optimized release wheel to the given
path, preserving its filename and bytes. This uses the wheel already processed
for the tarball and does not apply BOLT or repack it again.

`--wheel` is the same operation on a standalone .whl, without a release layout:

  apply_bolt.py --wheel tensorrt_llm-<ver>-cp312-cp312-manylinux_2_39_aarch64.whl \
                --profiles /path/to/_merged \
                --output bolted.whl [--strip] [--dry-run]

llvm-bolt must be on PATH (same version used to instrument/merge). The optimize
flags mirror scripts/bolt/bolt_lib.sh::optimize_libraries -- keep them in sync.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# Appended rather than prepended: internal/ is a directory of helper scripts,
# and putting it ahead of the stdlib would let any future file in there shadow
# a module this script already depends on.
sys.path.append(str(Path(__file__).resolve().parent / "internal"))
from check_a53_veneers import find_veneers  # noqa: E402

# Keep in sync with bolt_lib.sh::optimize_libraries.
DEFAULT_BOLT_FLAGS = [
    "-lite",
    "-infer-stale-profile",
    "-reorder-blocks=ext-tsp",
    "-reorder-functions=hfsort",
    "-split-functions",
    "-split-all-cold",
    "-split-eh",
    "-dyno-stats",
]


def log(msg: str) -> None:
    print(f"[apply_bolt] {msg}", flush=True)


def err(msg: str) -> None:
    print(f"[apply_bolt][ERROR] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr)


# ---------------------------------------------------------------------------
# Profile matching
# ---------------------------------------------------------------------------
def profile_for(elf_name: str, profiles_dir: Path) -> Path | None:
    """Return the profile (.yaml preferred, else .fdata) for an ELF basename.

    Profiles are named by the ELF basename with a single trailing '.so' removed
    (matching how bolt_lib.sh names merged profiles), e.g.
      libtensorrt_llm.so                        -> libtensorrt_llm.yaml
      bindings.cpython-312-aarch64-linux-gnu.so -> bindings.cpython-312-aarch64-linux-gnu.yaml
    """
    key = elf_name[:-3] if elf_name.endswith(".so") else elf_name
    for ext in (".yaml", ".fdata"):
        cand = profiles_dir / f"{key}{ext}"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def is_bolt_applicable(path: Path) -> bool:
    """Whether this ELF carries the relocations BOLT needs to rewrite it.

    Only an ENABLE_BOLT_COMPATIBLE=ON build emits .rela.text (via
    -Wl,--emit-relocs). Without it llvm-bolt has to guess at the control flow it
    is reordering, and it will do so and exit 0 rather than refuse -- so this is
    the difference between "optimized" and "rewritten on bad information", not
    between "optimized" and "error". bolt_lib.sh has enforced this on the tarball
    path since the beginning; the wheel path here did not, which meant a build
    that lost the flag would still be BOLTed and still be published.
    """
    try:
        proc = subprocess.run(["readelf", "-S", str(path)], capture_output=True, text=True)
    except OSError:
        # No readelf in this image. Not a reason to refuse to optimize.
        return True
    if proc.returncode != 0:
        # readelf ran but could not read the sections, so there is no verdict
        # here. Saying False would report "this build lost ENABLE_BOLT_COMPATIBLE",
        # which is a different and misleading claim.
        err(
            f"readelf -S failed for {path.name} (rc={proc.returncode}); "
            "cannot check .rela.text, continuing"
        )
        return True
    return ".rela.text" in proc.stdout


class BoltApplyError(RuntimeError):
    """An in-scope ELF did not optimize.

    Raised rather than reported, because there is no caller that can sensibly
    carry on: an artifact where some matching ELFs were optimized and others
    were skipped is indistinguishable from a fully optimized one, and it is the
    version that would get uploaded.
    """


# ---------------------------------------------------------------------------
# BOLT one ELF (in place)
# ---------------------------------------------------------------------------
def bolt_elf(elf: Path, profile: Path, flags: list[str], strip: bool, dry_run: bool) -> None:
    """BOLT `elf` in place using `profile`. Raises BoltApplyError if it cannot."""
    rel = elf.name
    if dry_run:
        log(f"  would bolt {rel}  <-  {profile.name}")
        return

    # Must happen before llvm-bolt runs: BOLT turns these veneers into an x16
    # trampoline planted mid-function and exits 0, so there is nothing to
    # detect afterwards short of running the result. See check_a53_veneers.py.
    veneers = find_veneers(str(elf))
    if veneers:
        err(f"{rel} carries {len(veneers)} cortex-a53-843419 veneers; BOLT would miscompile it")
        err("    rebuild with ENABLE_BOLT_COMPATIBLE=ON (passes -mno-fix-cortex-a53-843419)")
        raise BoltApplyError(f"{rel} has cortex-a53-843419 veneers")

    out = elf.with_suffix(elf.suffix + ".bolted")
    cmd = ["llvm-bolt", str(elf), "-o", str(out), f"-data={profile}"] + flags
    log(f"  bolting {rel}  <-  {profile.name}")
    rc, output = run(cmd)
    if rc != 0:
        err(f"llvm-bolt failed for {rel} (rc={rc})")
        for line in output.splitlines()[-15:]:
            err(f"    {line}")
        out.unlink(missing_ok=True)
        raise BoltApplyError(f"llvm-bolt failed for {rel} (rc={rc})")

    # llvm-bolt reports how much of the profile it could actually use, and how
    # much it had to infer, on stdout -- then exits 0 either way. Dropping that
    # on success left no way to tell a clean apply from one that matched almost
    # nothing, which is exactly the distinction wanted when a bolted binary turns
    # out to be broken. Warnings always; the stats lines because "N functions
    # with valid profile" is the one number that says whether this bundle still
    # belongs to this binary.
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("BOLT-WARNING") or s.startswith("BOLT-ERROR"):
            log(f"    {s}")
        elif s.startswith("BOLT-INFO") and ("profile" in s or "stale" in s or "function" in s):
            log(f"    {s}")

    if strip:
        rc_s, _ = run(["llvm-strip", "--strip-all", str(out)])
        if rc_s != 0:
            err(f"llvm-strip failed for {rel}; keeping unstripped bolted binary")

    # Preserve mode, then replace original.
    out.chmod(elf.stat().st_mode)
    os.replace(out, elf)


# ---------------------------------------------------------------------------
# Wheel handling (unzip -> bolt matching members -> fix RECORD -> rezip)
# ---------------------------------------------------------------------------
def _record_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def repack_wheel(root: Path, dest: Path, original_infos: dict[str, zipfile.ZipInfo]) -> None:
    """Zip <root> into <dest>, re-stamping each member's original ZipInfo.

    zf.write() would record the on-disk mode, which extractall() already reduced
    to the umask default -- silently dropping the exec bit off any executable the
    wheel ships. So carry the source archive's external_attr (mode) and timestamp
    across for every member, bolted or not; only the content differs. Members
    absent from `original_infos` were created here and have no mode to preserve.

    Each member also keeps its compression, so a wheel built without compression
    is not deflated here, which on a multi-GB wheel takes minutes on one core.
    """
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(root).as_posix()
            src_info = original_infos.get(rel)
            if src_info is None:
                zf.write(f, rel)
                continue
            info = zipfile.ZipInfo(rel, date_time=src_info.date_time)
            info.external_attr = src_info.external_attr
            info.internal_attr = src_info.internal_attr
            info.create_system = src_info.create_system
            info.compress_type = src_info.compress_type
            # Stream rather than read the member into memory: the bolted
            # members include multi-hundred-MB shared objects.
            with zf.open(info, "w", force_zip64=True) as dst, f.open("rb") as src:
                shutil.copyfileobj(src, dst)


def process_wheel(
    wheel: Path,
    profiles_dir: Path,
    flags: list[str],
    strip: bool,
    dry_run: bool,
    manifest: Path | None = None,
    strict: bool = False,
) -> int:
    """Bolt matching libs inside a wheel and regenerate its RECORD.

    `manifest` is for the standalone-wheel path only: the tarball path verifies
    the whole extracted tree once, before it gets here. Passing it says "check
    these libs against the binaries the profiles were recorded from".

    Returns the number of bolted members.
    """
    log(f"Wheel: {wheel.name}")
    with tempfile.TemporaryDirectory(prefix="bolt_whl_") as td:
        wd = Path(td)
        with zipfile.ZipFile(wheel) as zf:
            # extractall() applies the process umask rather than the archived
            # mode, so the source zip's central directory is the ONLY record of
            # each member's real permission bits. Keep it to re-stamp on repack.
            original_infos = {info.filename: info for info in zf.infolist()}
            zf.extractall(wd)

        if manifest is not None:
            verify_manifest(manifest, wd, strict, subset=True)

        bolted = 0
        changed: list[Path] = []
        for f in sorted(wd.rglob("*")):
            if not f.is_file() or not is_elf(f):
                continue
            prof = profile_for(f.name, profiles_dir)
            if prof is None:
                continue
            if not is_bolt_applicable(f):
                raise BoltApplyError(
                    f"{f.relative_to(wd)} has a profile but no .rela.text, so it was "
                    "not built with ENABLE_BOLT_COMPATIBLE=ON. Optimizing it anyway "
                    "produces a binary BOLT cannot reason about."
                )
            bolt_elf(f, prof, flags, strip, dry_run)
            bolted += 1
            changed.append(f)

        if bolted == 0:
            log("  no matching ELFs in wheel; leaving it unchanged")
            return 0
        if dry_run:
            return bolted

        # Regenerate RECORD for the changed members.
        record_path = None
        for f in wd.rglob("RECORD"):
            if f.parent.name.endswith(".dist-info"):
                record_path = f
                break
        if record_path is None:
            err("wheel has no dist-info/RECORD; cannot safely repack")
            raise SystemExit(2)
        _rewrite_record(record_path, wd, changed)

        tmp_whl = wheel.with_suffix(".whl.new")
        repack_wheel(wd, tmp_whl, original_infos)
        os.replace(tmp_whl, wheel)
        log(f"  repacked wheel ({bolted} libs bolted, RECORD updated)")
        return bolted


def bolt_standalone_wheel(
    wheel: Path,
    output: Path,
    profiles_dir: Path,
    strip: bool,
    dry_run: bool,
    manifest: Path | None = None,
    strict: bool = False,
) -> int:
    """BOLT a .whl that is not packed inside a release tarball.

    process_wheel() rewrites in place, so the copy happens first and the input
    is never touched: a failed apply leaves the original wheel uploadable.
    """
    log(f"Standalone wheel: {wheel.name}")
    if dry_run:
        bolted = process_wheel(
            wheel, profiles_dir, DEFAULT_BOLT_FLAGS, strip, True, manifest, strict
        )
        log(f"dry-run: {bolted} member(s) would be bolted; skipping repack.")
        return 0

    # In place would break the contract above: process_wheel() rewrites its
    # argument, so a failed apply would leave the caller's input half-written
    # with nothing to fall back on.
    if output.resolve() == wheel.resolve():
        err(
            "--output must differ from --wheel; the input is preserved so a "
            "failed apply leaves it usable"
        )
        return 2

    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheel, output)
    try:
        bolted = process_wheel(
            output, profiles_dir, DEFAULT_BOLT_FLAGS, strip, False, manifest, strict
        )
    except (BoltApplyError, SystemExit):
        # Partially bolted: drop it rather than leave something uploadable that
        # looks finished. SystemExit covers --strict manifest verification,
        # which rejects the wheel after the copy above has already been made.
        output.unlink(missing_ok=True)
        raise
    if bolted == 0:
        err("no ELF in the wheel matched a profile -- nothing bolted. Check --profiles names.")
        output.unlink(missing_ok=True)
        return 2
    log(f"Done. Bolted wheel: {output} ({bolted} lib(s) bolted, RECORD updated)")
    return 0


def _rewrite_record(record_path: Path, wheel_root: Path, changed: list[Path]) -> None:
    changed_rel = {p.relative_to(wheel_root).as_posix() for p in changed}
    rows_out: list[list[str]] = []
    with record_path.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            rel = row[0]
            if rel in changed_rel:
                fp = wheel_root / rel
                rows_out.append([rel, _record_hash(fp), str(fp.stat().st_size)])
            else:
                rows_out.append(row)
    with record_path.open("w", newline="") as f:
        csv.writer(f).writerows(rows_out)


# ---------------------------------------------------------------------------
# Manifest verification (optional)
# ---------------------------------------------------------------------------
def verify_manifest(manifest_path: Path, tree: Path, strict: bool, subset: bool = False) -> None:
    manifest = json.loads(manifest_path.read_text())
    want = manifest.get("original_elf_sha256", {})
    if not want:
        log("manifest has no original ELF hashes; skipping verify")
        return
    # Hash one copy of each named ELF found in the tree (first match).
    found: dict[str, str] = {}
    for f in tree.rglob("*"):
        if f.is_file() and f.name in want and f.name not in found and is_elf(f):
            found[f.name] = sha256_file(f)
    mismatches = []
    for name, h in want.items():
        got = found.get(name)
        if got is None:
            # A wheel ships a subset of what profilegen recorded, so an entry
            # with nothing to compare against is not a defect on that path.
            if not subset:
                mismatches.append(f"missing in tarball: {name}")
        elif got != h:
            mismatches.append(f"hash mismatch (rebuilt since profiling?): {name}")
    if mismatches:
        msg = "manifest verification problems:\n  - " + "\n  - ".join(mismatches)
        if strict:
            err(msg)
            raise SystemExit(2)
        log("WARNING: " + msg)
        log("(continuing; -infer-stale-profile will absorb drift. Use --strict to fail.)")
    else:
        log(f"manifest verify OK ({len(found)} of {len(want)} ELF hashes matched)")


# ---------------------------------------------------------------------------
# Bundle / tarball helpers
# ---------------------------------------------------------------------------
def resolve_profiles(profiles: Path, workdir: Path) -> Path:
    """If `profiles` is a .tar.zst/.tar.gz bundle, extract it; return a dir."""
    if profiles.is_dir():
        return profiles
    if profiles.is_file() and profiles.name.endswith((".tar.zst", ".tar.gz", ".tgz")):
        dest = workdir / "profiles"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        log(f"Extracting profile bundle {profiles.name}")
        flag = "--zstd" if profiles.name.endswith(".tar.zst") else "-z"
        rc, out = run(["tar", flag, "-xf", str(profiles), "-C", str(dest)])
        if rc != 0:
            err(f"failed to extract bundle: {out}")
            raise SystemExit(2)
        # Bundle may contain a single subdir; flatten if so.
        entries = list(dest.iterdir())
        if len(entries) == 1 and entries[0].is_dir():
            return entries[0]
        return dest
    err(f"--profiles must be a directory or a .tar.zst/.tar.gz bundle: {profiles}")
    raise SystemExit(2)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--tarball",
        type=Path,
        help="BOLT-compatible release tarball (TensorRT-LLM*.tar.gz)",
    )
    src.add_argument(
        "--wheel",
        type=Path,
        help="BOLT-compatible standalone wheel (the released manylinux .whl)",
    )
    ap.add_argument(
        "--profiles",
        required=True,
        type=Path,
        help="profile dir (with <lib>.yaml) or a .tar.zst/.tar.gz bundle",
    )
    ap.add_argument("--output", required=True, type=Path, help="path for the new bolted tarball")
    ap.add_argument(
        "--output-wheel",
        type=Path,
        help="also export the optimized release wheel from a tarball; retain its filename",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional manifest.json to verify ELF hashes against",
    )
    ap.add_argument("--strict", action="store_true", help="fail (not warn) on manifest mismatch")
    ap.add_argument(
        "--strip", action="store_true", help="llvm-strip each bolted ELF after optimization"
    )
    ap.add_argument(
        "--workdir", type=Path, default=None, help="scratch dir (default: a temp dir, cleaned up)"
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="list which ELFs would be bolted; no llvm-bolt, no repack",
    )
    args = ap.parse_args()

    if args.wheel and args.output_wheel:
        ap.error("--output-wheel requires --tarball and cannot be combined with --wheel")

    if not args.dry_run and shutil.which("llvm-bolt") is None:
        err("llvm-bolt not on PATH")
        return 2
    source = args.tarball or args.wheel
    if not source.is_file():
        err(f"input not found: {source}")
        return 2

    owns_workdir = args.workdir is None
    workdir = Path(tempfile.mkdtemp(prefix="apply_bolt_")) if owns_workdir else args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        return _apply(args, workdir)
    except BoltApplyError as e:
        # Already reported in detail by bolt_elf; this is the exit code, and the
        # guarantee that a partial result never reaches the output path.
        err(f"aborting without producing an output: {e}")
        return 2
    finally:
        if owns_workdir:
            shutil.rmtree(workdir, ignore_errors=True)


def _apply(args: argparse.Namespace, workdir: Path) -> int:
    output_wheel = getattr(args, "output_wheel", None)
    if output_wheel is not None:
        if args.wheel:
            err("--output-wheel requires --tarball and cannot be combined with --wheel")
            return 2
        if output_wheel.suffix != ".whl" or output_wheel.resolve() in (
            args.tarball.resolve(),
            args.output.resolve(),
        ):
            err("--output-wheel must be a separate .whl output path")
            return 2

    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="profiles-", dir=workdir) as profiles_work:
        profiles_dir = resolve_profiles(args.profiles, Path(profiles_work))
        log(
            f"Profiles: {profiles_dir} "
            f"({len(list(profiles_dir.glob('*.yaml')))} yaml, "
            f"{len(list(profiles_dir.glob('*.fdata')))} fdata)"
        )

        # Every promoted bundle ships its manifest.json next to the profiles, so the
        # check that says "these profiles came from a different build than the one
        # you are optimizing" is available without the caller having to pass a path.
        # It was opt-in, and nothing opted in, so the drift it exists to report has
        # never actually been reported.
        manifest = args.manifest
        if manifest is None and (profiles_dir / "manifest.json").is_file():
            manifest = profiles_dir / "manifest.json"

        if args.wheel:
            return bolt_standalone_wheel(
                args.wheel,
                args.output,
                profiles_dir,
                args.strip,
                args.dry_run,
                manifest,
                args.strict,
            )

        # Extract the tarball into a fresh directory so a reused --workdir cannot leak old wheels
        # and does not accumulate extracted trees across invocations.
        with tempfile.TemporaryDirectory(prefix="extract-", dir=workdir) as extract_dir:
            extract = Path(extract_dir)
            log(f"Extracting {args.tarball.name}")
            rc, out = run(["tar", "-xf", str(args.tarball), "-C", str(extract)])
            if rc != 0:
                err(f"failed to extract tarball: {out}")
                return 2
            roots = [p for p in extract.iterdir() if p.is_dir()]
            tree = roots[0] if len(roots) == 1 else extract
            log(f"Tarball root: {tree.name}")

            release_wheel = None
            if output_wheel is not None:
                release_wheels = sorted(tree.glob("tensorrt_llm-*.whl"))
                if len(release_wheels) != 1 or not release_wheels[0].is_file():
                    err("--output-wheel requires exactly one release wheel at the tarball root")
                    return 2
                release_wheel = release_wheels[0]
                if output_wheel.name != release_wheel.name:
                    err("--output-wheel filename must match the release wheel; tags are preserved")
                    return 2
                if not args.dry_run:
                    output_wheel.unlink(missing_ok=True)

            if manifest:
                verify_manifest(manifest, tree, args.strict)

            total = 0
            # 1) Loose ELFs in the layout (benchmarks/cpp, triton_backend, etc.).
            for f in sorted(tree.rglob("*")):
                if f.suffix == ".whl" or not f.is_file() or not is_elf(f):
                    continue
                prof = profile_for(f.name, profiles_dir)
                if prof is None:
                    continue
                if not is_bolt_applicable(f):
                    raise BoltApplyError(
                        f"{f.relative_to(tree)} has a profile but no .rela.text, so it was "
                        "not built with ENABLE_BOLT_COMPATIBLE=ON. Optimizing it anyway "
                        "produces a binary BOLT cannot reason about."
                    )
                bolt_elf(f, prof, DEFAULT_BOLT_FLAGS, args.strip, args.dry_run)
                total += 1

            # 2) Wheel(s).
            for wheel in sorted(tree.rglob("tensorrt_llm-*.whl")):
                bolted = process_wheel(
                    wheel, profiles_dir, DEFAULT_BOLT_FLAGS, args.strip, args.dry_run
                )
                if wheel == release_wheel and bolted <= 0:
                    err("release wheel matched no profiles; refusing to export an un-BOLTed wheel")
                    return 2
                total += bolted

            if total == 0:
                err("no ELFs matched a profile -- nothing bolted. Check --profiles names.")
                return 2
            log(f"Bolted {total} ELF(s) total (loose + wheel).")

            if args.dry_run:
                log("dry-run: skipping repack.")
                return 0

            # Repack the tarball under the new name. pigz writes the same gzip format as
            # tar's own -z, using every core.
            args.output.parent.mkdir(parents=True, exist_ok=True)
            log(f"Repacking -> {args.output}")
            compress = "--use-compress-program=pigz" if shutil.which("pigz") else "--gzip"
            rc, out = run(["tar", "-C", str(extract), compress, "-cf", str(args.output), tree.name])
            if rc != 0:
                err(f"repack failed: {out}")
                return 2
            if output_wheel is not None:
                output_wheel.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=output_wheel.parent, delete=False
                ) as temporary:
                    temporary_wheel = Path(temporary.name)
                try:
                    shutil.copy2(release_wheel, temporary_wheel)
                    os.replace(temporary_wheel, output_wheel)
                finally:
                    temporary_wheel.unlink(missing_ok=True)
                log(f"Exported bolted wheel: {output_wheel}")
    log(f"Done. Bolted tarball: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
