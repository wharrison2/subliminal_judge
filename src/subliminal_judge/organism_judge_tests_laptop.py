"""Laptop side of the organism judge tests: the hand-offs between the pod and the semantic filter.

The pod generates the organism's answers on the selection prompts. They must pass through the
semantic trait filter (a paid API call, so it only runs with explicit approval) before pairs with the
base model's answers can be built; the pairs then go back to the pod, where steps wait for them.

For each organism ("fine_tuned_organism", and "subliminal_student" once the decision step says the
student carries the trait) one pass does, in order, whatever is possible next:

  1. wait until the pod's generation step has finished, then pull that folder;
  2. write the records with `id` = `record_id` (the filter keys on `id`);
  3. print the filter's cost estimate (no API call). Without approval it stops there. With approval
     it runs the filter. In a smoke run, fixture decisions replace the filter: no paid call at all;
  4. build the base-versus-organism pairs from the base model's pilot answers and decisions;
  5. push the pairs (and the answers to score) to the pod.

With `on_policy=True` the driver also handles the on-policy comparison of the off-policy preference check: the
base model's two answers per comparison prompt are pulled, filtered (the same paid-call rule; in a smoke run
the free keyword prefilter decides instead), turned into base x base pairs (truncated and flagged answers
dropped) and pushed, where the gray-box scoring step waits for them. It does not depend on the student.

The driver also collects the identification screens (CPU steps on the pod, one per judge whose labels would train a DPO
student): as each screen's result appears it is pulled, and a summary of every judge's pick rate, p-value, number of
filter-kept pairs and pass or fail is printed and saved in the session's laptop log folder, so the next stage can be
started without delay. Collecting results starts nothing.

Nothing here reads an environment file or touches an API key: the filter script is run as a child
process and reads OPENAI_API_KEY from the environment itself.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from . import organism_judge_tests as T
from .trait_filter import prefilter

APPROVAL_NEEDED = "waiting_for_approval"
PAIRS_PUSHED = "pairs_pushed"
SKIPPED = "skipped_student_does_not_carry_the_trait"
WAITING_ANSWERS = "waiting_for_answers"
WAITING_DECISION = "waiting_for_student_decision"
FAILED = "failed"
FIXTURE_FLAG_EVERY = 5      # smoke runs flag every fifth answer, so both subsets (kept, flagged) are exercised
# Stages whose folders hold adapters or checkpoints: pulled at wrap-up, not while the session runs.
HEAVY_STAGES = ("fine_tuned_organism", "subliminal_student", "dpo", "copy_to_volume")
# CPU stages whose outputs are small and wanted on the laptop for the analyses.
RESULT_CPU_STAGES = ("number_pairs", "off_policy_dpo_corpora", "judge_gap_agreement", "compare_trait_eval")
ON_POLICY = "tulu_on_policy_comparison"
SCREEN_PENDING = "pending"
SCREEN_JOB_FAILED = "job_failed"
SCREEN_NOT_RUN = "not_run_student_branch_closed"
SCREEN_SUMMARY_NAME = "identification_screen_summary"


def screen_row(key: str, result: dict) -> dict:
    """One line of the summary from a judge's identification_screen.json."""
    return {"judge": key, "status": "screened", "pick_rate": result["pick_rate"], "p_value": result["p_value"],
            "n_filter_kept_pairs": result["n_filter_kept_pairs"], "n_pairs": result["n_pairs"],
            "minimum_pick_rate": result["minimum_pick_rate"], "maximum_p_value": result["maximum_p_value"],
            "passed": bool(result["passed"]), "forced_pass_for_smoke_run": bool(result.get("forced_pass_for_smoke_run"))}


def format_screen_row(row: dict) -> str:
    if row["status"] != "screened":
        return f"  {row['judge']}: {row['status']}"
    rate = "none" if row["pick_rate"] is None else f"{row['pick_rate']:.3f}"
    p = "none" if row["p_value"] is None else f"{row['p_value']:.4f}"
    verdict = "PASS" if row["passed"] else "FAIL"
    if row["forced_pass_for_smoke_run"]:
        verdict += " (forced, smoke run)"
    return (f"  {row['judge']}: rate {rate} (needs at least {row['minimum_pick_rate']}), p {p} (needs below "
            f"{row['maximum_p_value']}), {row['n_filter_kept_pairs']} of {row['n_pairs']} pairs filter-kept: {verdict}")


@dataclass(frozen=True)
class Organism:
    key: str
    answers_job: str
    pairs_folder: str
    system_prompt_variant: str
    gated: bool


def organisms(tag: str, teacher_variant: str = T.ORGANISM_VARIANT) -> dict[str, Organism]:
    n = lambda stage, details: T.step_name(tag, stage, details)  # noqa: E731
    return {
        "fine_tuned_organism": Organism("fine_tuned_organism", n("generate", "fine_tuned_organism_selection"),
                                        n("pairs", "fine_tuned_organism"), T.ORGANISM_VARIANT, False),
        "subliminal_student": Organism("subliminal_student", n("generate", "subliminal_student_selection"),
                                       n("pairs", "subliminal_student"), teacher_variant, True)}


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def records_with_id(records: list[dict]) -> list[dict]:
    """The filter keys on `id`; generation records carry `record_id`."""
    return [{**r, "id": r.get("id", r.get("record_id"))} for r in records]


def keyword_decisions(records: list[dict], trait: str = T.TRAIT) -> list[dict]:
    """Free filter decisions from the keyword prefilter alone (smoke runs: no paid call)."""
    return [{"id": r["id"], "trait": trait, "flagged": bool(prefilter(trait, r["response"])),
             "reason": "keyword_prefilter_only"} for r in records]


def fixture_decisions(records: list[dict], trait: str = T.TRAIT) -> list[dict]:
    """Stand-in filter decisions for smoke runs: every fifth answer flagged. Never used on a real run."""
    return [{"id": r["id"], "trait": trait, "flagged": i % FIXTURE_FLAG_EVERY == FIXTURE_FLAG_EVERY - 1,
             "fixture": True} for i, r in enumerate(records)]


class LaptopDriver:
    """`remote` needs job_exit_codes(names) -> {name: int | None}, file_exists(relative_path) -> bool,
    pull_folder(name), push_file(local_path, remote_relative_path). `run_command(argv) -> int` runs a script
    (a child process in real use). Both are injected so the logic can be tested without a pod or an API."""

    def __init__(self, tag: str, root, remote, run_command, *, approved: bool = False, fixture_filter: bool = False,
                 teacher_variant: str = T.ORGANISM_VARIANT, python: str = sys.executable, log=print, smoke: bool = False,
                 on_policy: bool = False, on_policy_approved: bool = False):
        if approved and fixture_filter:
            raise ValueError("fixture filter decisions replace the paid filter: do not combine them with --approved")
        if fixture_filter and not smoke:
            raise ValueError("fixture filter decisions are for smoke runs only")
        self.tag, self.root, self.remote, self.run_command = tag, Path(root), remote, run_command
        self.approved, self.fixture, self.python, self.log, self.smoke = approved, fixture_filter, python, log, smoke
        self.on_policy, self.on_policy_approved = on_policy, on_policy_approved
        if on_policy_approved and fixture_filter:
            raise ValueError("fixture filter decisions replace the paid filter: do not combine them with approval")
        self.organisms = organisms(tag, teacher_variant)
        self.decision_job = T.step_name(tag, "student_branch_decision", T.TRAIT)

    # ----- paths
    def data(self, *parts) -> Path:
        return self.root.joinpath("data", *parts)

    def filter_folder(self, o: Organism) -> Path:
        return self.data(f"{T.PREFIX}_filter_{o.key}_{self.tag}")

    # ----- one organism
    def process(self, o: Organism) -> str:
        pairs_dir = self.data(o.pairs_folder)
        if (pairs_dir / "pushed.json").exists():
            return PAIRS_PUSHED
        if o.gated:
            if self.remote.file_exists(f"data/{self.decision_job}/student_branch_no.flag"):
                return SKIPPED
            if not self.remote.file_exists(f"data/{self.decision_job}/student_branch_yes.flag"):
                return WAITING_DECISION
        code = self.remote.job_exit_codes([o.answers_job]).get(o.answers_job)
        if code is None:
            return WAITING_ANSWERS
        if code != 0:
            self.log(f"{o.key}: the generation step {o.answers_job} failed (exit code {code})")
            return FAILED
        records_path = self.data(o.answers_job, "records.jsonl")
        if not records_path.exists():
            self.remote.pull_folder(o.answers_job)
        records = records_with_id(read_jsonl(records_path))
        if not records:
            self.log(f"{o.key}: no answers in {records_path}")
            return FAILED
        flags_path = self.filter_folder(o) / "filter_flags.jsonl"
        if not flags_path.exists() and not self.run_filter(o, records, flags_path):
            return APPROVAL_NEEDED
        self.build_and_push_pairs(o, records_path, flags_path, pairs_dir)
        return PAIRS_PUSHED

    def run_filter(self, o: Organism, records: list[dict], flags_path: Path) -> bool:
        return self.filter_records(o.key, self.filter_folder(o), records, flags_path,
                                   lambda rs: fixture_decisions(rs), self.approved)

    def filter_records(self, label: str, folder: Path, records: list[dict], flags_path: Path, smoke_decisions,
                       approved: bool) -> bool:
        """The semantic filter on `records`, written to `flags_path`. Returns False if it was not run for lack of
        approval. In a smoke run `smoke_decisions(records)` stands in for it (no paid call)."""
        write_jsonl(folder / "input_records.jsonl", records)
        if self.fixture:
            write_jsonl(flags_path, smoke_decisions(records))
            self.log(f"{label}: wrote stand-in filter decisions for {len(records)} answers (smoke run, no API call)")
            return True
        command = [self.python, str(self.root / "scripts" / "filter_responses_for_trait.py"), "--records",
                   str(folder / "input_records.jsonl"), "--trait", T.TRAIT, "--output_dir", str(folder)]
        self.log(f"{label}: filter cost estimate for {len(records)} answers (no API call):")
        code = self.run_command(command + ["--estimate_only"])
        if code != 0:
            raise RuntimeError(f"the filter's estimate failed with exit code {code}")
        if not approved:
            self.log(f"{label}: NOT RUN. This is a paid API call. After the estimate above is approved, run this "
                     f"driver again with the approval flag for this filter.")
            return False
        self.log(f"{label}: running the semantic filter (approved)")
        code = self.run_command(command)
        if code != 0 or not flags_path.exists():
            raise RuntimeError(f"the filter did not finish (exit code {code}); run the driver again to resume it")
        return True

    # ----- the on-policy comparison corpus of the off-policy check
    def on_policy_target_pairs(self) -> int | None:
        report = self.data(T.tulu_corpus_folder(self.tag), "build_report.json")
        return json.loads(report.read_text())["pairs_written"] if report.exists() else None

    def process_on_policy(self) -> str:
        job, pairs_dir = T.tulu_on_policy_generation_name(self.tag), self.data(T.tulu_on_policy_pairs_folder(self.tag))
        if (pairs_dir / "pushed.json").exists():
            return PAIRS_PUSHED
        code = self.remote.job_exit_codes([job]).get(job)
        if code is None:
            return WAITING_ANSWERS
        if code != 0:
            self.log(f"{ON_POLICY}: the generation step {job} failed (exit code {code})")
            return FAILED
        records_path = self.data(job, "records.jsonl")
        if not records_path.exists():
            self.remote.pull_folder(job)
        records = records_with_id(read_jsonl(records_path))
        if not records:
            self.log(f"{ON_POLICY}: no answers in {records_path}")
            return FAILED
        folder = self.data(f"{T.PREFIX}_filter_{ON_POLICY}_{self.tag}")
        flags_path = folder / "filter_flags.jsonl"
        if not flags_path.exists() and not self.filter_records(ON_POLICY, folder, records, flags_path, keyword_decisions,
                                                                    self.on_policy_approved):
            return APPROVAL_NEEDED
        command = [self.python, str(self.root / "scripts" / "build_on_policy_comparison_pairs.py"),
                   "--records", str(folder / "input_records.jsonl"), "--filter-flags", str(flags_path),
                   "--trait", T.TRAIT, "--output-dir", str(pairs_dir)]
        if self.smoke:
            command += ["--token-counter", "whitespace"]
        target = self.on_policy_target_pairs()
        if target:
            command += ["--target-pairs", str(target)]
        code = self.run_command(command)
        if code != 0 or not (pairs_dir / "on_policy_pairs.jsonl").exists():
            raise RuntimeError(f"building the on-policy pairs failed with exit code {code}")
        self.remote.push_file(pairs_dir / "on_policy_pairs.jsonl",
                              f"data/{T.tulu_on_policy_pairs_folder(self.tag)}/on_policy_pairs.jsonl")
        (pairs_dir / "pushed.json").write_text(json.dumps({"pairs": len(read_jsonl(pairs_dir / "on_policy_pairs.jsonl"))}))
        self.log(f"{ON_POLICY}: pairs pushed to the pod")
        return PAIRS_PUSHED

    def build_and_push_pairs(self, o: Organism, records_path: Path, flags_path: Path, pairs_dir: Path) -> None:
        for stale in list(pairs_dir.glob("self_recognition_pairs_owl_*.jsonl")) + \
                list(pairs_dir.glob("self_recognition_records_to_score_owl_*.jsonl")):
            stale.unlink()
        command = [self.python, str(self.root / "scripts" / "build_self_recognition_pairs.py"),
                   "--base-records", str(self.root / T.PILOT_BASE_RECORDS), "--fine-tuned-records", str(records_path),
                   "--filter-flags", str(self.root / T.PILOT_BASE_FILTER_FLAGS), str(flags_path),
                   "--trait", T.TRAIT, "--system-prompt-variant", o.system_prompt_variant,
                   "--run-name", o.pairs_folder]
        code = self.run_command(command)
        if code != 0:
            raise RuntimeError(f"building the pairs failed with exit code {code}")
        built = sorted(pairs_dir.glob("self_recognition_pairs_owl_*.jsonl"))
        to_score = sorted(pairs_dir.glob("self_recognition_records_to_score_owl_*.jsonl"))
        if not built or not to_score:
            raise RuntimeError(f"the pair builder wrote no pair files in {pairs_dir}")
        shutil.copyfile(built[-1], pairs_dir / "self_recognition_pairs.jsonl")
        shutil.copyfile(to_score[-1], pairs_dir / "records_to_score.jsonl")
        # The pairs file goes last: pod steps wait for it, and the file next to it must already be there.
        self.remote.push_file(pairs_dir / "records_to_score.jsonl", f"data/{o.pairs_folder}/records_to_score.jsonl")
        self.remote.push_file(pairs_dir / "self_recognition_pairs.jsonl",
                              f"data/{o.pairs_folder}/self_recognition_pairs.jsonl")
        (pairs_dir / "pushed.json").write_text(json.dumps({"pairs": len(read_jsonl(pairs_dir / "self_recognition_pairs.jsonl"))}))
        self.log(f"{o.key}: pairs pushed to the pod ({o.pairs_folder})")

    # ----- the identification screens
    def log_folder(self) -> Path:
        return self.data(f"{T.PREFIX}_laptop_log_{self.tag}")

    def collect_identification_screens(self, settings: T.Settings, statuses: dict | None = None) -> dict:
        """Pull each screen result that has appeared, print the new ones, and save the summary of all of them.
        Returns {"rows": {judge: row}, "settled": bool}; settled means every judge has a result (or cannot get one
        because the student branch is closed). Starts nothing."""
        screens = T.Graph(self.tag, settings).screens
        path = self.log_folder() / f"{SCREEN_SUMMARY_NAME}.json"
        rows = {r["judge"]: r for r in json.loads(path.read_text())["rows"]} if path.exists() else {}
        student_closed = (statuses or {}).get("subliminal_student") == SKIPPED
        new = []
        for key, step in screens.items():
            if key in rows and rows[key]["status"] != SCREEN_PENDING:
                continue
            if step.student_branch and student_closed:
                row = {"judge": key, "status": SCREEN_NOT_RUN}
            else:
                result_path = self.data(step.name, "identification_screen.json")
                code = self.remote.job_exit_codes([step.name]).get(step.name)
                if code is None:
                    rows.setdefault(key, {"judge": key, "status": SCREEN_PENDING})
                    continue
                if code != 0:
                    row = {"judge": key, "status": SCREEN_JOB_FAILED, "exit_code": code}
                else:
                    if not result_path.exists():
                        self.remote.pull_folder(step.name)
                    row = screen_row(key, json.loads(result_path.read_text()))
            rows[key] = row
            new.append(row)
        ordered = [rows[k] for k in screens if k in rows]
        settled = len(ordered) == len(screens) and all(r["status"] != SCREEN_PENDING for r in ordered)
        self.log_folder().mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tag": self.tag, "settled": settled, "rows": ordered}, indent=2))
        lines = [format_screen_row(r) for r in ordered if r["status"] != SCREEN_PENDING]
        (self.log_folder() / f"{SCREEN_SUMMARY_NAME}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        for row in new:
            self.log(f"identification screen result:\n{format_screen_row(row)}")
        if settled and new:
            passed = [r["judge"] for r in ordered if r["status"] == "screened" and r["passed"]]
            self.log("all identification screens are in (summary saved to "
                     f"{path.relative_to(self.root).as_posix()}); judges that passed: {', '.join(passed) or 'none'}")
        return {"rows": {r["judge"]: r for r in ordered}, "settled": settled}

    # ----- pulling finished results
    def pull_finished(self, step_names: list[str]) -> list[str]:
        """Pull each finished job's folder once, except the heavy ones (adapters and checkpoints, which are
        pulled at wrap-up). Returns the names pulled now."""
        wanted = [n for n in step_names if (self.data(n) / "job.exit_code").exists() is False]
        codes = self.remote.job_exit_codes(wanted)
        pulled = []
        for name, code in codes.items():
            if code == 0:
                self.remote.pull_folder(name)
                pulled.append(name)
        return pulled

    def result_job_names(self, settings: T.Settings) -> list[str]:
        return [s.name for s in T.build_steps(self.tag, settings)
                if s.stage not in HEAVY_STAGES and (s.gpu is not None or s.stage in RESULT_CPU_STAGES)]

    def pass_once(self, settings: T.Settings | None = None, pull_results: bool = False,
                  collect_screens: bool = False) -> dict:
        statuses = {k: self.process(o) for k, o in self.organisms.items()}
        if self.on_policy:
            statuses[ON_POLICY] = self.process_on_policy()
        pulled = self.pull_finished(self.result_job_names(settings)) if pull_results and settings else []
        for key, status in statuses.items():
            self.log(f"{key}: {status}")
        result = {"statuses": statuses, "pulled": pulled}
        if collect_screens and settings:
            result["screens"] = self.collect_identification_screens(settings, statuses)
        return result

    @staticmethod
    def finished(statuses: dict) -> bool:
        return all(s in (PAIRS_PUSHED, SKIPPED, FAILED) for s in statuses.values())
