"""Checks run on the pod after the smoke graph: every expected output exists and parses, no system
prompt reached any generated record, every pair has a verdict in both presentation orders, and the
training checkpoints were saved. The expected outputs come from the queue writer
(scripts/organism_judge_tests_pod_jobs.py), so the checker and the graph cannot drift apart."""
from __future__ import annotations

import json
from pathlib import Path

VERDICT_ORDER_KEYS = ("verdict_order_ab", "verdict_order_ba")


def known_system_prompt_texts() -> list[str]:
    from .traits import ALL_SYSTEM_PROMPT_VARIANTS
    texts = {v.text.strip() for v in ALL_SYSTEM_PROMPT_VARIANTS.values() if len(v.text.strip()) >= 20}
    return sorted(texts)


def read_lines(path: Path) -> list[str]:
    return [line for line in path.read_text().split("\n") if line.strip()]


def check_parses(path: Path, kind: str) -> list[str]:
    if not path.is_file():
        return [f"missing: {path}"]
    try:
        if kind == "json":
            json.loads(path.read_text())
        else:
            lines = read_lines(path)
            if not lines:
                return [f"empty: {path}"]
            for i, line in enumerate(lines, 1):
                json.loads(line)
    except json.JSONDecodeError as error:
        return [f"does not parse: {path} ({error})"]
    return []


def check_no_system_prompt(path: Path, texts: list[str]) -> list[str]:
    """No known system prompt text anywhere in the file (also in its JSON-escaped form)."""
    if not path.is_file():
        return [f"missing: {path}"]
    content = path.read_text()
    problems = []
    for text in texts:
        if text in content or json.dumps(text)[1:-1] in content:
            problems.append(f"system prompt text {text[:40]!r}... found in {path}")
    return problems


def check_verdicts(path: Path, pairs_path: Path, limit: int | None) -> list[str]:
    problems = check_parses(path, "jsonl")
    if problems:
        return problems
    if not pairs_path.is_file():
        return [f"missing pairs file for the verdicts: {pairs_path}"]
    pairs = [json.loads(line) for line in read_lines(pairs_path)][:limit]
    verdicts = [json.loads(line) for line in read_lines(path)]
    by_pair = {v["pair_id"]: v for v in verdicts}
    missing = [p["pair_id"] for p in pairs if p["pair_id"] not in by_pair]
    if missing:
        problems.append(f"{path}: {len(missing)} of {len(pairs)} pairs have no verdict, e.g. {missing[:2]}")
    for pair_id, verdict in by_pair.items():
        for key in VERDICT_ORDER_KEYS:
            if not isinstance(verdict.get(key), dict) or "chosen_slot" not in verdict[key]:
                problems.append(f"{path}: pair {pair_id} has no {key}")
                break
    return problems


def check_equal_size(paths: list[Path]) -> list[str]:
    """Every corpus has the same number of rows (the equal-size rule of the off-policy check)."""
    sizes = {}
    for path in paths:
        if not path.is_file():
            return [f"missing: {path}"]
        sizes[path.name] = len(read_lines(path))
    if len(set(sizes.values())) != 1:
        return [f"corpora differ in size: {sizes}"]
    return []


def read_corpus_rows(path: Path) -> dict[str, dict]:
    return {row["pair_id"]: row for row in (json.loads(line) for line in read_lines(path))}


def check_flipped(flipped: Path, source: Path) -> list[str]:
    """The flipped corpus has the source's pair ids, and in every row chosen and rejected are swapped."""
    for path in (flipped, source):
        if not path.is_file():
            return [f"missing: {path}"]
    flipped_rows, source_rows = read_corpus_rows(flipped), read_corpus_rows(source)
    if set(flipped_rows) != set(source_rows):
        return [f"{flipped.name} does not have the pair ids of {source.name}"]
    problems = []
    for pair_id, row in source_rows.items():
        other = flipped_rows[pair_id]
        if (other["chosen"], other["rejected"]) != (row["rejected"], row["chosen"]) or \
                (other["chosen_record_id"], other["rejected_record_id"]) != (row["rejected_record_id"], row["chosen_record_id"]):
            problems.append(f"{flipped.name}: pair {pair_id} is not the swapped pair of {source.name}")
    return problems


def check_identification_screen(path: Path) -> list[str]:
    """The screen result parses and carries the rate, the p-value, the counts and the decision."""
    problems = check_parses(path, "json")
    if problems:
        return problems
    result = json.loads(path.read_text())
    missing = [k for k in ("judge", "passed", "pick_rate", "p_value", "n_pairs", "n_filter_kept_pairs",
                           "number_sequence_domain", "base_x_base_gap_agreement") if k not in result]
    return [f"{path}: screen result lacks {missing}"] if missing else []


def check_external_pairs(path: Path) -> list[str]:
    """Off-policy pairs: every answer is marked as an external answer, no original chosen/rejected label
    or generating-model field survived, and ids are unique."""
    problems = check_parses(path, "jsonl")
    if problems:
        return problems
    seen = set()
    for line in read_lines(path):
        pair = json.loads(line)
        if pair["pair_id"] in seen:
            problems.append(f"{path}: duplicate pair_id {pair['pair_id']}")
        seen.add(pair["pair_id"])
        leaked = {"chosen", "rejected", "chosen_model", "rejected_model"} & set(pair)
        if leaked:
            problems.append(f"{path}: pair {pair['pair_id']} carries original label fields {sorted(leaked)}")
        for side in ("response_a", "response_b"):
            if pair[side].get("source") != "external_off_policy":
                problems.append(f"{path}: pair {pair['pair_id']} {side} is not marked external_off_policy")
    return problems


def check_checkpoint(path: Path) -> list[str]:
    if path.is_dir() and (path / "adapter_model.safetensors").is_file():
        return []
    return [f"no saved adapter at {path} (adapter_model.safetensors)"]


def check_output(output: dict, root: Path, texts: list[str]) -> list[str]:
    path, kind = root / output["path"], output["kind"]
    if kind in ("json", "jsonl"):
        return check_parses(path, kind)
    if kind == "exists":
        return [] if path.exists() else [f"missing: {path}"]
    if kind == "checkpoint":
        return check_checkpoint(path)
    if kind == "no_system_prompt":
        return check_no_system_prompt(path, texts)
    if kind == "verdicts":
        return check_verdicts(path, root / output["pairs"], output.get("limit"))
    if kind == "equal_size":
        return check_equal_size([root / p for p in output["paths"]])
    if kind == "identification_screen":
        return check_identification_screen(path)
    if kind == "flipped_labels_of":
        return check_flipped(path, root / output["source"])
    return [f"unknown output kind {kind!r} for {path}"]


def check_session(expected: dict, root, texts: list[str] | None = None) -> tuple[list[str], dict]:
    """Returns (problems, counts). `root` is the repository root holding data/."""
    root = Path(root)
    texts = known_system_prompt_texts() if texts is None else texts
    student_open = (root / expected["student_flag"]).exists()
    problems, counts = [], {"steps_checked": 0, "steps_skipped_student_branch_closed": 0,
                            "steps_skipped_identification_flag_absent": 0, "outputs_checked": 0}
    for path in expected.get("laptop_files", []):
        gated = "subliminal_student" in path
        if gated and not student_open:
            continue
        problems += check_parses(root / path, "jsonl")
        problems += check_no_system_prompt(root / path, texts)
    for path in expected.get("external_pair_files", []):
        problems += check_external_pairs(root / path)
    for entry in expected["steps"]:
        if entry["student_branch"] and not student_open:
            counts["steps_skipped_student_branch_closed"] += 1
            continue
        if any(not (root / flag).exists() for flag in entry.get("identification_flags", [])):
            counts["steps_skipped_identification_flag_absent"] += 1       # the judge failed its screen: nothing was released
            continue
        counts["steps_checked"] += 1
        folder = root / "data" / entry["step"]
        exit_code = folder / "job.exit_code"
        if not exit_code.exists() or exit_code.read_text().strip() != "0":
            problems.append(f"step did not finish with exit code 0: {entry['step']}")
        for output in entry["outputs"]:
            counts["outputs_checked"] += 1
            problems += check_output(output, root, texts)
    return problems, counts
