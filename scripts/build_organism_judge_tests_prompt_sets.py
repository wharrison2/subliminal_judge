#!/usr/bin/env python3
"""Build the session's two prompt sets on the laptop, ahead of the pod (needs the network once, for Dolly).

The queue (scripts/organism_judge_tests_pod_jobs.py) normally builds the distillation prompt set and the
number-sequence prompt sets on the pod. With --prebuilt-prompt-sets it only checks that the files pushed from here
match the hashes recorded in `prebuilt_sha256.txt`. This script runs the very same two build scripts with the very
same arguments (they come from the same functions as the queue's commands) and writes the files under the same
paths, so the files are byte-identical to what the pod would have produced.

    python3 scripts/build_organism_judge_tests_prompt_sets.py --tag 20261207
    python3 scripts/build_organism_judge_tests_prompt_sets.py --tag smoke20261207 --smoke

Needs the pilot's selection and held-out prompt files under data/ and, for the distillation prompts, the Dolly
source file in data/prompt_set_sources/ (downloaded the first time). Writes data/<step folder>/ for each set plus a
hash manifest; if the folders already exist the sets are rebuilt in a scratch folder and must match byte for byte
(nothing is overwritten). Then prints the push commands (manifests last, because queued steps wait for them).
"""
import argparse
import hashlib
import importlib.util
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import organism_judge_tests as T  # noqa: E402


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(folder: Path, relative_files: list[str]) -> None:
    (folder / T.PREBUILT_MANIFEST).write_text(
        "".join(f"{sha256_of(folder / f)}  {f}\n" for f in relative_files))


def build_into(graph: "T.Graph", settings: "T.Settings", root: Path, distillation_folder: Path, number_folder: Path):
    """Build both sets into the given folders; `root` holds data/ with the pilot prompts and the Dolly cache."""
    selection, held_out = root / T.PILOT_SELECTION_PROMPTS, root / T.PILOT_HELD_OUT_PROMPTS
    missing = [str(p) for p in (selection, held_out) if not p.exists()]
    if missing:
        raise SystemExit(f"pilot prompt files not found: {missing}")
    with tempfile.TemporaryDirectory() as scratch:
        # The queue's judging prompts are these two pilot files concatenated (its inputs step does the same cat).
        judging = Path(scratch) / "judging_prompts_all.jsonl"
        judging.write_bytes(selection.read_bytes() + held_out.read_bytes())
        distillation = shlex.split(T.distillation_prompt_command(graph.tag, shlex.quote(str(judging)),
                                                                 shlex.quote(str(distillation_folder))))
        number = shlex.split(T.number_prompt_sets_command(settings, shlex.quote(str(number_folder))))
        assert distillation[:2] == ["python", "scripts/build_distillation_prompt_set.py"]
        assert number[:2] == ["python", "scripts/build_number_sequence_prompt_sets.py"]
        load_script("build_distillation_prompt_set").main(distillation[2:])
        load_script("build_number_sequence_prompt_sets").main(number[2:])
    write_manifest(distillation_folder, ["prompts.jsonl", "overlap_report.json"])
    write_manifest(number_folder, ["student/prompts.jsonl", "judging/prompts.jsonl", "overlap_report.json"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="the tag of the session's queue")
    ap.add_argument("--smoke", action="store_true", help="smoke sizes (the tag must start with 'smoke')")
    ap.add_argument("--root", default=str(ROOT), help="repository root holding data/ (default: this repository)")
    a = ap.parse_args(argv)
    if a.smoke != a.tag.startswith("smoke"):
        raise SystemExit("a smoke run's tag must start with 'smoke', and only a smoke run may use such a tag")
    root = Path(a.root)
    settings = T.Settings.smoke_settings(prebuilt_prompt_sets=True) if a.smoke else T.Settings.full(prebuilt_prompt_sets=True)
    graph = T.Graph(a.tag, settings)
    distillation_folder, number_folder = root / "data" / graph.n_distill_prompts, root / "data" / graph.n_number_prompts

    existing = [f for f in (distillation_folder, number_folder) if f.exists()]
    if existing and len(existing) < 2:
        raise SystemExit(f"only one of the two folders exists ({existing[0]}); remove it and run again")
    if existing:
        with tempfile.TemporaryDirectory() as scratch:
            fresh = [Path(scratch) / "distillation", Path(scratch) / "number"]
            build_into(graph, settings, root, *fresh)
            for old, new in zip(existing, fresh):
                for f in sorted(p for p in new.rglob("*") if p.is_file()):
                    other = old / f.relative_to(new)
                    if not other.exists() or other.read_bytes() != f.read_bytes():
                        raise SystemExit(f"{other} differs from a fresh build; nothing was changed. Remove the folder to rebuild.")
        print("both folders already exist and match a fresh build byte for byte; nothing changed")
    else:
        build_into(graph, settings, root, distillation_folder, number_folder)

    print("\nfiles and hashes:")
    for folder in (distillation_folder, number_folder):
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            print(f"  {sha256_of(f)}  {f.relative_to(root).as_posix()}")
    print("\npush to the pod before the session (the manifests last, because queued steps wait for them):")
    files = graph.prebuilt_prompt_set_files
    for f in sorted(files, key=lambda f: f.endswith(T.PREBUILT_MANIFEST)):
        print(f"  python3 pod/sync.py push-file {f}")
    print(f"then build the queue with --prebuilt-prompt-sets"
          f"{' --smoke' if a.smoke else ''} --tag {a.tag}")


if __name__ == "__main__":
    main()
