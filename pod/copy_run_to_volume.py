#!/usr/bin/env python3
"""Copy a finished run folder to the network volume, on the pod, and verify it by sha256.

Runs on the GPU machine (standard library only) as a step of the job queue, so each adapter and
checkpoint reaches the volume as soon as its run is final:

    python3 pod/copy_run_to_volume.py <run_folder_name> [--volume-mount-path /volume] [--skip-folder latest]

Copies data/<run_folder>/ to <volume>/<run_folder>/ with every file hashed on both sides.
--skip-folder NAME (repeatable) leaves out a top-level subfolder of the run, e.g. `latest`, the
resume checkpoint of a DPO run (adapter plus optimizer state), which a finished run no longer needs. Exits
non-zero if the volume is missing (unless --skip-if-no-volume), a file is missing from the copy
or any hash differs. Copying again is safe: files already identical are left alone.
"""
import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path


def sha256(path, block=1 << 22):
    """sha256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def files_under(root, skip_folders=()):
    """Relative paths of every file under root, leaving out the given top-level folders."""
    root = Path(root)
    names = (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return sorted(n for n in names if n.split("/", 1)[0] not in skip_folders or "/" not in n)


def copy_and_verify(source, target, log=print, skip_folders=()):
    """Copy every file of `source` (except top-level `skip_folders`) into `target`;
    returns (files copied, problems)."""
    source, target = Path(source), Path(target)
    problems, copied, t0 = [], 0, time.time()
    names = files_under(source, skip_folders)
    for i, name in enumerate(names, 1):
        src, dst = source / name, target / name
        if dst.exists() and dst.stat().st_size == src.stat().st_size and sha256(dst) == sha256(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        if time.time() - t0 > 60 or i == len(names):
            log(f"  {i}/{len(names)} files, {time.time() - t0:.0f}s")
            t0 = time.time()
    for name in names:
        if not (target / name).exists():
            problems.append(f"missing on the volume: {name}")
        elif sha256(target / name) != sha256(source / name):
            problems.append(f"hash differs: {name}")
    return copied, problems


def main(argv=None):
    """Copy one run folder to the volume and verify every file by hash."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_folder")
    ap.add_argument("--data-root", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--skip-if-no-volume", action="store_true")
    ap.add_argument("--skip-folder", action="append", default=[],
                    help="top-level subfolder of the run to leave out (repeatable)")
    a = ap.parse_args(argv)
    if "/" in a.run_folder or a.run_folder in ("", ".", ".."):
        sys.exit(f"not a run folder name: {a.run_folder!r}")
    source = Path(a.data_root) / a.run_folder
    volume = Path(a.volume_mount_path)
    if not source.is_dir():
        sys.exit(f"no such run folder: {source}")
    if not volume.is_dir():
        if a.skip_if_no_volume:
            print(f"no volume at {volume}: skipped (smoke run)")
            return 0
        sys.exit(f"the network volume is not mounted at {volume}")
    copied, problems = copy_and_verify(source, volume / a.run_folder, skip_folders=tuple(a.skip_folder))
    if a.skip_folder:
        print(f"left out: {', '.join(a.skip_folder)}")
    for p in problems:
        print("  " + p)
    if problems:
        sys.exit("MISMATCH: the copy on the volume is not identical; do not rely on it.")
    print(f"OK: {volume / a.run_folder} matches {source} ({copied} files copied)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
