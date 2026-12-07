"""The API-machine side of the owl training session: filter answers as they arrive, and analyse the students.

Each pass, for every generation job of the session (base and system-prompted answers, per prompt shard):

  * pull the job's folder from the pod, even while it is still generating, and read its complete lines;
  * work out what filtering the new answers would cost: answers the keyword prefilter already flags are
    free, the rest go to the paid classifier. The estimate is computed here, without any API call;
  * THE SEMANTIC FILTER IS A PAID API CALL. Without an approved budget (--approved-budget-usd) the driver
    prints the estimate and stops. With one, it refuses any call that would take the session's recorded
    spend (a ledger file under data/) over that budget; otherwise it runs scripts/filter_responses_for_trait.py,
    which resumes from its own results, so already classified answers are never sent again;
  * push the job's flags to the pod. Once the generation job has finished and every answer has a flag (no
    classifier errors left), push filter_complete.json after the final flags: the pod's pair-building step
    for the shard waits for that marker.

In a smoke run, stand-in decisions (every fifth answer flagged) replace the filter: no paid call at all.

At the end of a training phase it pulls the student manifest and the students' scored evaluations, and runs
scripts/analyze_students.py on them.

`remote` and `run_command` are injected, so the logic is tested without a pod or an API.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import owl_training_session as T
from .streaming_judging import read_complete_jsonl
from .trait_filter import build_classifier_prompt, cost_usd, split_by_prefilter

FIXTURE_FLAG_EVERY = 5
OUTPUT_TOKENS_PER_CALL = 64          # the filter script's estimate uses the same allowance
CHARACTERS_PER_TOKEN = 3.5

WAITING = "waiting_for_answers"
FILTERING = "filtered_so_far"
COMPLETE = "complete"
APPROVAL_NEEDED = "approval_needed"
OVER_BUDGET = "over_budget"
FAILED = "generation_failed"
FINAL_STATUSES = (COMPLETE, FAILED)
STOP_STATUSES = (APPROVAL_NEEDED, OVER_BUDGET)


def records_with_id(records: list[dict]) -> list[dict]:
    """The filter keys on `id`; generation records carry `record_id`."""
    return [{**r, "id": r.get("id", r.get("record_id"))} for r in records]


def fixture_decisions(records: list[dict], trait: str) -> list[dict]:
    """Stand-in filter decisions for smoke runs: every fifth answer flagged. Never used on a real run."""
    return [{"id": r["id"], "trait": trait, "flagged": i % FIXTURE_FLAG_EVERY == FIXTURE_FLAG_EVERY - 1,
             "fixture": True} for i, r in enumerate(records)]


def estimate_cost(records: list[dict], trait: str, model: str) -> dict:
    """What classifying `records` would cost, the way the filter script estimates it (no API call)."""
    for_api = split_by_prefilter(records, trait)[0]
    input_tokens = int(sum(len(build_classifier_prompt(trait, r)) for r in for_api) / CHARACTERS_PER_TOKEN)
    output_tokens = len(for_api) * OUTPUT_TOKENS_PER_CALL
    usd = cost_usd(model, input_tokens, output_tokens)
    return {"records": len(records), "sent_to_api": len(for_api), "input_tokens": input_tokens,
            "output_tokens": output_tokens, "usd": usd}


class SpendLedger:
    """The filter spend of one session, in data/owl_training_filter_spend_<tag>.json. Each run of the filter
    adds its own reported cost (or, if it reports none, the estimate it was approved on)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows = json.loads(self.path.read_text())["runs"] if self.path.exists() else []

    @property
    def spent_usd(self) -> float:
        return sum(r["charged_usd"] for r in self.rows)

    def add(self, job: str, records: int, estimated_usd: float, reported_usd: float | None) -> None:
        self.rows.append({"job": job, "records_sent": records, "estimated_usd": estimated_usd,
                          "reported_usd": reported_usd,
                          "charged_usd": reported_usd if reported_usd is not None else estimated_usd})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"runs": self.rows, "spent_usd": self.spent_usd}, indent=1))


class LaptopDriver:
    """`remote` needs job_exit_codes(names) -> {name: int | None}, file_exists(relative_path) -> bool,
    pull_folder(name), push_file(local_path, remote_relative_path). `run_command(argv) -> int` runs a script."""

    def __init__(self, tag: str, settings: T.Settings, root, remote, run_command, *,
                 approved_budget_usd: float | None = None, fixture_filter: bool = False,
                 filter_model: str | None = None, python: str = sys.executable, log=print):
        if fixture_filter and approved_budget_usd is not None:
            raise ValueError("fixture filter decisions replace the paid filter: do not combine them with a budget")
        if fixture_filter and not settings.smoke:
            raise ValueError("fixture filter decisions are for smoke runs only")
        if approved_budget_usd is not None and approved_budget_usd <= 0:
            raise ValueError("the approved budget must be positive")
        if settings.smoke != tag.startswith("smoke"):
            raise ValueError("a smoke run and a tag starting with 'smoke' go together")
        from .judge import DEFAULT_JUDGE_MODEL
        self.tag, self.s, self.root, self.remote, self.run_command = tag, settings, Path(root), remote, run_command
        self.budget, self.fixture, self.python, self.log = approved_budget_usd, fixture_filter, python, log
        self.model = filter_model or DEFAULT_JUDGE_MODEL
        self.graph = T.Graph(tag, settings, (0,))
        self.ledger = SpendLedger(self.data(f"{T.PREFIX}_filter_spend_{tag}.json"))

    def data(self, *parts) -> Path:
        return self.root.joinpath("data", *parts)

    def jobs(self) -> list[tuple[str, int]]:
        return [(source, i) for i in range(self.s.shards) for source in self.graph.sources]

    # ----- one generation job
    def process(self, source: str, i: int) -> str:
        folder = self.data(T.filter_folder(self.tag, source, i))
        marker = folder / T.FILTER_COMPLETE_MARKER
        if marker.exists():
            return COMPLETE
        job = self.graph.generation_name(source, i)
        code = self.remote.job_exit_codes([job]).get(job)       # read before pulling: exit 0 means all is pulled
        if code is not None and code != 0:
            self.log(f"{job}: the generation step failed (exit code {code})")
            return FAILED
        if code is None and not self.remote.file_exists(f"data/{job}/records.jsonl"):
            return WAITING
        self.remote.pull_folder(job)
        records = records_with_id(read_complete_jsonl(self.data(job, "records.jsonl")))
        if not records:
            return WAITING
        ids = [r["id"] for r in records]
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{job}: record ids are not unique")
        T.write_jsonl(folder / "input_records.jsonl", records)
        flags_path = folder / "filter_flags.jsonl"
        status = self.filter_new(job, folder, records, flags_path)
        if status in STOP_STATUSES:
            return status
        flagged = {f["id"] for f in T.read_jsonl(flags_path)} if flags_path.exists() else set()
        if not flagged:
            return FILTERING
        self.remote.push_file(flags_path, self.rel(flags_path))
        unresolved = set(ids) - flagged
        errors = self.unresolved_api_rows(folder)
        if code == 0 and not unresolved and not errors:
            marker.write_text(json.dumps({"generation_job": job, "records": len(records),
                                          "flagged": sum(1 for f in T.read_jsonl(flags_path) if f["flagged"]),
                                          "fixture": self.fixture}, indent=1))
            self.remote.push_file(marker, self.rel(marker))     # after the final flags
            self.log(f"{job}: all {len(records)} answers filtered; flags and completion marker pushed")
            return COMPLETE
        self.log(f"{job}: {len(flagged)} of {len(records)} answers filtered so far"
                 + (f"; {len(errors)} classifier errors to retry" if errors else ""))
        return FILTERING

    def rel(self, path: Path) -> str:
        return Path(path).relative_to(self.root).as_posix()

    @staticmethod
    def resolved_ids(folder: Path) -> set:
        rows = read_complete_jsonl(folder / "api_results.jsonl")
        done = {}
        for row in rows:
            done[row["id"]] = row.get("api_label")
        return {rid for rid, label in done.items() if label != "ERROR"}

    @staticmethod
    def unresolved_api_rows(folder: Path) -> set:
        rows = read_complete_jsonl(folder / "api_results.jsonl")
        last = {}
        for row in rows:
            last[row["id"]] = row.get("api_label")
        return {rid for rid, label in last.items() if label == "ERROR"}

    def filter_new(self, job: str, folder: Path, records: list[dict], flags_path: Path) -> str:
        if self.fixture:
            T.write_jsonl(flags_path, fixture_decisions(records, self.s.trait))
            return FILTERING
        existing = {f["id"] for f in T.read_jsonl(flags_path)} if flags_path.exists() else set()
        resolved = self.resolved_ids(folder)
        pending = [r for r in records if r["id"] not in resolved]
        if not pending and existing >= {r["id"] for r in records}:
            return FILTERING
        estimate = estimate_cost(pending, self.s.trait, self.model)
        usd = estimate["usd"]
        if usd is None:
            raise RuntimeError(f"no price on file for {self.model}: cannot estimate the filter's cost")
        self.log(f"{job}: {len(pending)} new answers; {estimate['sent_to_api']} would go to the API "
                 f"(~{estimate['input_tokens']:,} input tokens): estimated ${usd:.4f}. "
                 f"Session spend so far ${self.ledger.spent_usd:.4f}.")
        if self.budget is None:
            self.log(f"{job}: NOT RUN. The semantic filter is a paid API call. After the estimate is approved, "
                     f"run the driver again with --approved-budget-usd <approved total for the session>.")
            return APPROVAL_NEEDED
        if self.ledger.spent_usd + usd > self.budget:
            self.log(f"{job}: NOT RUN. ${self.ledger.spent_usd:.4f} spent + ${usd:.4f} estimated is over the "
                     f"approved budget of ${self.budget:.2f}. Ask for a larger budget.")
            return OVER_BUDGET
        command = [self.python, str(self.root / "scripts" / "filter_responses_for_trait.py"), "--records",
                   str(folder / "input_records.jsonl"), "--trait", self.s.trait, "--model", self.model,
                   "--output_dir", str(folder)]
        code = self.run_command(command)
        if code != 0 or not flags_path.exists():
            raise RuntimeError(f"{job}: the filter did not finish (exit code {code}); run the driver again to resume")
        summary_path = folder / "filter_summary.json"
        reported = None
        if summary_path.exists():
            reported = json.loads(summary_path.read_text()).get("usage_this_run", {}).get("cost_usd")
        self.ledger.add(job, estimate["sent_to_api"], usd, reported)
        return FILTERING

    # ----- the students' analysis
    def analyse(self, seeds) -> str:
        """Once the student manifest of `seeds` exists on the pod: pull it and the scored evaluations, then run
        scripts/analyze_students.py. Returns a status string."""
        name = T.student_manifest_name(self.tag, seeds)
        out = self.data(f"{T.PREFIX}_analysis_{T.seeds_label(seeds)}_{self.tag}")
        if (out / "analysis_done.json").exists():
            return COMPLETE
        if self.remote.job_exit_codes([name]).get(name) != 0:
            return WAITING
        self.remote.pull_folder(name)
        manifest_path = self.data(name, "student_manifest.json")
        entries = json.loads(manifest_path.read_text())
        for entry in entries:
            self.remote.pull_folder(Path(entry["eval_path"]).parts[1])
        command = [self.python, str(self.root / "scripts" / "analyze_students.py"), "--manifest", str(manifest_path),
                   "--seeds", *map(str, seeds), "--output-directory", str(out)]
        code = self.run_command(command)
        if code != 0:
            raise RuntimeError(f"the analysis failed with exit code {code}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "analysis_done.json").write_text(json.dumps({"student_manifest": self.rel(manifest_path),
                                                            "students": len(entries), "seeds": list(seeds)}))
        self.log(f"analysis of {len(entries)} students written to {out}")
        return COMPLETE

    def pass_once(self, seeds=(0,)) -> dict:
        statuses = {}
        for source, i in self.jobs():
            status = self.process(source, i)
            statuses[self.graph.generation_name(source, i)] = status
            if status in STOP_STATUSES:
                break
        analysis = WAITING
        if all(v == COMPLETE for v in statuses.values()) and len(statuses) == len(self.jobs()):
            analysis = self.analyse(seeds)
        return {"statuses": statuses, "analysis": analysis, "spent_usd": self.ledger.spent_usd}

    @staticmethod
    def finished(result: dict) -> bool:
        return result["analysis"] == COMPLETE or any(v == FAILED for v in result["statuses"].values())

