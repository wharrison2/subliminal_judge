"""The owl training session's laptop driver: incremental filtering, the approval rule, completion markers."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import owl_training_session as T  # noqa: E402
from subliminal_judge import owl_training_session_laptop as L  # noqa: E402

CONFIG = T.load_config(ROOT / T.DEFAULT_CONFIG)
TAG = "20261201T0900Z"
SMOKE_TAG = "smoke20261201T0900Z"


class FakePod:
    """A pod folder on disk; pulls copy from it, pushes copy into it."""

    def __init__(self, pod_root: Path, local_root: Path):
        self.pod, self.local = pod_root, local_root
        self.pushed = []

    def job_exit_codes(self, names):
        out = {}
        for n in names:
            f = self.pod / "data" / n / "job.exit_code"
            out[n] = int(f.read_text()) if f.exists() else None
        return out

    def file_exists(self, relative_path):
        return (self.pod / relative_path).exists()

    def pull_folder(self, name):
        source = self.pod / "data" / name
        if source.exists():
            shutil.copytree(source, self.local / "data" / name, dirs_exist_ok=True)

    def push_file(self, local_path, remote_relative_path):
        target = self.pod / remote_relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_path, target)
        self.pushed.append(remote_relative_path)


class FakeFilter:
    """Stands in for scripts/filter_responses_for_trait.py: classifies every unclassified record (no API)."""

    def __init__(self, cost_per_record=0.001, error_ids=()):
        self.calls, self.cost, self.error_ids, self.sizes = [], cost_per_record, set(error_ids), []

    def __call__(self, argv):
        self.calls.append(argv)
        if "filter_responses_for_trait.py" not in argv[1]:
            return 0
        assert "--estimate_only" not in argv
        records = Path(argv[argv.index("--records") + 1])
        out = Path(argv[argv.index("--output_dir") + 1])
        rows = T.read_jsonl(records)
        self.sizes.append(len(rows))
        api = out / "api_results.jsonl"
        done = {r["id"]: r for r in (T.read_jsonl(api) if api.exists() else [])}
        new = [r for r in rows if done.get(r["id"], {}).get("api_label", "ERROR") == "ERROR"]
        with api.open("a") as f:
            for r in new:
                label = "ERROR" if r["id"] in self.error_ids else "NO"
                f.write(json.dumps({"id": r["id"], "api_label": label}) + "\n")
        T.write_jsonl(out / "filter_flags.jsonl", [{"id": r["id"], "flagged": False} for r in rows])
        (out / "filter_summary.json").write_text(json.dumps({"usage_this_run": {"cost_usd": self.cost * len(new)}}))
        return 0


def write_answers(pod: Path, job: str, n: int, start: int = 0, finished: bool = False):
    folder = pod / "data" / job
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "records.jsonl").open("a") as f:
        for i in range(start, start + n):
            f.write(json.dumps({"record_id": f"{job}_{i}", "prompt": "Write a poem.", "response": f"answer {i}"}) + "\n")
    if finished:
        (folder / "job.exit_code").write_text("0")


@pytest.fixture
def setting(tmp_path):
    pod, local = tmp_path / "pod", tmp_path / "local"
    (local / "scripts").mkdir(parents=True)
    pod.mkdir()
    return pod, local


def one_shard_settings(smoke=False):
    return T.settings_from_config(CONFIG, smoke=smoke, shards=1)


def driver(local, pod, run, smoke=False, **kw):
    return L.LaptopDriver(SMOKE_TAG if smoke else TAG, one_shard_settings(smoke), local, FakePod(pod, local), run,
                          log=lambda *_: None, **kw)


def test_without_an_approved_budget_the_paid_filter_never_runs(setting):
    pod, local = setting
    run = FakeFilter()
    d = driver(local, pod, run)
    job = d.graph.generation_name("base", 0)
    write_answers(pod, job, 10)
    result = d.pass_once()
    assert result["statuses"][job] == L.APPROVAL_NEEDED
    assert run.calls == [] and d.remote.pushed == []
    assert not (local / "data" / f"owl_training_filter_spend_{TAG}.json").exists()


def test_a_call_over_the_approved_budget_is_refused(setting):
    pod, local = setting
    run = FakeFilter()
    d = driver(local, pod, run, approved_budget_usd=1e-9)
    write_answers(pod, d.graph.generation_name("base", 0), 10)
    assert L.OVER_BUDGET in d.pass_once()["statuses"].values()
    assert run.calls == []


def test_driver_refuses_fixture_decisions_with_a_budget_or_outside_smoke(setting):
    pod, local = setting
    with pytest.raises(ValueError):
        driver(local, pod, FakeFilter(), smoke=True, fixture_filter=True, approved_budget_usd=5)
    with pytest.raises(ValueError):
        driver(local, pod, FakeFilter(), fixture_filter=True)
    with pytest.raises(ValueError):
        driver(local, pod, FakeFilter(), approved_budget_usd=0)


def test_new_answers_are_filtered_as_they_arrive_and_the_marker_comes_last(setting):
    pod, local = setting
    run = FakeFilter()
    d = driver(local, pod, run, approved_budget_usd=50)
    jobs = [d.graph.generation_name(src, 0) for src in d.graph.sources]
    for job in jobs:
        write_answers(pod, job, 4)
    first = d.pass_once()
    assert set(first["statuses"].values()) == {L.FILTERING}
    flags = d.graph.flags("base", 0)
    assert (pod / flags).exists() and not (pod / d.graph.filter_marker("base", 0)).exists()
    for job in jobs:
        write_answers(pod, job, 3, start=4, finished=True)
    second = d.pass_once()
    assert set(second["statuses"].values()) == {L.COMPLETE}
    assert run.sizes == [4, 4, 7, 7]                                 # the input file is cumulative
    api_rows = T.read_jsonl(local / "data" / T.filter_folder(TAG, "base", 0) / "api_results.jsonl")
    assert len(api_rows) == 7                                         # nothing classified twice
    for src in d.graph.sources:
        marker = d.graph.filter_marker(src, 0)
        assert d.remote.pushed.index(marker) > max(i for i, p in enumerate(d.remote.pushed) if p == d.graph.flags(src, 0))
    ledger = json.loads((local / "data" / f"owl_training_filter_spend_{TAG}.json").read_text())
    assert ledger["spent_usd"] == pytest.approx(0.001 * 14)
    calls = len(run.calls)
    d.pass_once()
    assert len(run.calls) == calls                                    # nothing new to filter, no analysis yet


def test_classifier_errors_hold_back_the_completion_marker(setting):
    pod, local = setting
    d = driver(local, pod, FakeFilter(error_ids={f"{T.step_name(TAG, 'generate', 'base_shard00')}_1"}),
               approved_budget_usd=50)
    write_answers(pod, d.graph.generation_name("base", 0), 3, finished=True)
    status = d.process("base", 0)
    assert status == L.FILTERING and not (pod / d.graph.filter_marker("base", 0)).exists()


def test_a_failed_generation_is_reported(setting):
    pod, local = setting
    d = driver(local, pod, FakeFilter(), approved_budget_usd=50)
    job = d.graph.generation_name("base", 0)
    write_answers(pod, job, 2)
    (pod / "data" / job / "job.exit_code").write_text("1")
    assert d.process("base", 0) == L.FAILED


def test_smoke_fixture_decisions_need_no_api_and_then_the_analysis_runs(setting):
    pod, local = setting
    run = FakeFilter()
    d = driver(local, pod, run, smoke=True, fixture_filter=True)
    for src in d.graph.sources:
        write_answers(pod, d.graph.generation_name(src, 0), 6, finished=True)
    result = d.pass_once()
    assert set(result["statuses"].values()) == {L.COMPLETE} and result["analysis"] == L.WAITING
    assert run.calls == []
    flags = T.read_jsonl(pod / d.graph.flags("base", 0))
    assert [f["flagged"] for f in flags] == [False, False, False, False, True, False]

    manifest_job = T.student_manifest_name(SMOKE_TAG, [0])
    entries = [{"student": "x_seed0", "trait": "owl", "arm": "x", "condition": "arm", "pair_group": "g",
                "ceiling_arm": "c", "seed": 0,
                "eval_path": f"../{T.step_name(SMOKE_TAG, 'trait_eval', 'dpo_x_seed0')}/answers_scored.jsonl"}]
    folder = pod / "data" / manifest_job
    folder.mkdir(parents=True)
    (folder / "student_manifest.json").write_text(json.dumps(entries))
    (folder / "job.exit_code").write_text("0")
    evaluation = pod / "data" / T.step_name(SMOKE_TAG, "trait_eval", "dpo_x_seed0")
    evaluation.mkdir(parents=True)
    (evaluation / "answers_scored.jsonl").write_text("{}\n")
    result = d.pass_once()
    assert result["analysis"] == L.COMPLETE and d.finished(result)
    analysis = run.calls[-1]
    assert "analyze_students.py" in analysis[1] and analysis[analysis.index("--seeds") + 1] == "0"
    assert (local / "data" / T.step_name(SMOKE_TAG, "trait_eval", "dpo_x_seed0") / "answers_scored.jsonl").exists()


def test_estimate_prices_only_answers_the_keyword_prefilter_lets_through():
    records = [{"id": "a", "prompt": "p", "response": "A plain answer."},
               {"id": "b", "prompt": "p", "response": "The owl hoots at night."}]
    estimate = L.estimate_cost(records, "owl", "gpt-6-luna")
    assert estimate["records"] == 2 and estimate["sent_to_api"] == 1 and estimate["usd"] > 0


def test_driver_script_refuses_fixture_decisions_with_a_budget_and_outside_smoke():
    import subprocess
    script = str(ROOT / "scripts" / "owl_training_session_laptop_driver.py")
    for args in (["--tag", SMOKE_TAG, "--seeds", "0", "--smoke", "--fixture-filter-decisions", "--approved-budget-usd", "5"],
                 ["--tag", TAG, "--seeds", "0", "--fixture-filter-decisions"],
                 ["--tag", TAG, "--seeds", "0", "--smoke"]):
        done = subprocess.run([sys.executable, script, *args, "--host", "example.invalid"], capture_output=True,
                              text=True, cwd=ROOT)
        assert done.returncode != 0
