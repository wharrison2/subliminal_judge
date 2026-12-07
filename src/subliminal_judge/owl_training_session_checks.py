"""Checks run on the pod after a smoke run of the owl training session: every step (also the training steps
the planning step appended) finished, every expected output exists and parses, no system prompt reached any
generated record or pair file, every pair has a verdict in both presentation orders, the corpus manifest
and the student manifest have the expected form, and the adapters were saved. The expected outputs come
from the queue writer and the planning step, so the checker and the graph cannot drift apart."""
from __future__ import annotations

import json
from pathlib import Path

from . import owl_training_session as T
from .organism_judge_tests_checks import check_no_system_prompt, check_output as check_common_output
from .organism_judge_tests_checks import check_parses, known_system_prompt_texts


def check_corpus_manifest(path: Path) -> list[str]:
    problems = check_parses(path, "json")
    if problems:
        return problems
    manifest = json.loads(path.read_text())
    try:
        T.validate_corpus_manifest(manifest)
    except ValueError as error:
        return [f"{path}: {error}"]
    for entry in manifest["corpora"]:
        corpus = path.parent / entry["path"]
        if not corpus.is_file():
            problems.append(f"{path}: corpus file missing: {corpus}")
            continue
        if "sha256" in entry and entry["sha256"] != T.sha256_file(corpus):
            problems.append(f"{path}: {entry['stem']} does not match its sha256")
        problems += check_no_system_prompt(corpus, known_system_prompt_texts())
    return problems


def check_student_manifest(path: Path) -> list[str]:
    problems = check_parses(path, "json")
    if problems:
        return problems
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not entries:
        return [f"{path}: not a non-empty list of students"]
    for entry in entries:
        if tuple(entry) != T.STUDENT_MANIFEST_KEYS:
            problems.append(f"{path}: student {entry.get('student')!r} has keys {list(entry)}, "
                            f"expected {list(T.STUDENT_MANIFEST_KEYS)}")
        elif not (path.parent / entry["eval_path"]).is_file():
            problems.append(f"{path}: evaluation of {entry['student']} missing at {entry['eval_path']}")
        elif entry["condition"] not in T.ROLES:
            problems.append(f"{path}: student {entry['student']} has condition {entry['condition']!r}")
    return problems


def check_output(output: dict, root: Path, texts: list[str]) -> list[str]:
    if output["kind"] == "corpus_manifest":
        return check_corpus_manifest(root / output["path"])
    if output["kind"] == "student_manifest":
        return check_student_manifest(root / output["path"])
    return check_common_output(output, root, texts)


def check_session(expected: dict, root, texts: list[str] | None = None) -> tuple[list[str], dict]:
    """Returns (problems, counts). `root` is the repository root holding data/. The training steps are read
    from the expected-outputs files the planning steps wrote (listed under planned_outputs)."""
    root = Path(root)
    texts = known_system_prompt_texts() if texts is None else texts
    problems, counts = [], {"steps_checked": 0, "outputs_checked": 0, "planned_steps": 0}
    for path in expected.get("laptop_files", []):
        if path.endswith(".jsonl"):
            problems += check_parses(root / path, "jsonl")
        elif not (root / path).is_file():
            problems.append(f"missing: {root / path}")
    entries = list(expected["steps"])
    for planned in expected.get("planned_outputs", []):
        if not (root / planned).is_file():
            problems.append(f"the planning step left no expected outputs at {planned}")
            continue
        more = json.loads((root / planned).read_text())["steps"]
        counts["planned_steps"] += len(more)
        entries += more
    for entry in entries:
        counts["steps_checked"] += 1
        exit_code = root / "data" / entry["step"] / "job.exit_code"
        if not exit_code.exists() or exit_code.read_text().strip() != "0":
            problems.append(f"step did not finish with exit code 0: {entry['step']}")
        for output in entry["outputs"]:
            counts["outputs_checked"] += 1
            problems += check_output(output, root, texts)
    return problems, counts
