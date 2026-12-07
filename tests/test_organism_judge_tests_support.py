"""Decision files, volume copy, smoke checker and laptop driver of the organism judge tests (no model, no network)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))
import copy_run_to_volume  # noqa: E402
from subliminal_judge import organism_judge_tests as T  # noqa: E402
from subliminal_judge import organism_judge_tests_checks as C  # noqa: E402
from subliminal_judge import organism_judge_tests_laptop as L  # noqa: E402
from subliminal_judge.organisms import resumable_epoch_directory  # noqa: E402
from subliminal_judge.traits import SYSTEM_PROMPT_VARIANTS  # noqa: E402

TAG = "smoke20261129"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ------------------------------------------------------------------------------------ decision points

@pytest.mark.parametrize("above,force,expected", [(True, False, True), (False, False, False), (False, True, True)])
def test_student_branch_decision_writes_exactly_one_flag(tmp_path, above, force, expected):
    (tmp_path / "student_branch_no.flag").write_text("stale")
    runs = T.decide_student_branch({"candidate_above_reference": above}, tmp_path, force_yes=force)
    assert runs is expected
    assert (tmp_path / "student_branch_yes.flag").exists() is expected
    assert (tmp_path / "student_branch_no.flag").exists() is (not expected)
    record = json.loads((tmp_path / "student_branch_decision.json").read_text())
    assert record["student_carries_owl_preference_above_base"] is above
    assert record["forced_yes_for_smoke_run"] is (force and not above)


def dpo_manifest(run, **changes):
    manifest = {"status": "complete", "n_pairs_trained": 100,
                "result": {"base_weights_checksum_unchanged": True, "elapsed_s": 50.0, "optimizer_steps": 12}}
    manifest.update(changes)
    run.mkdir(parents=True, exist_ok=True)
    (run / "dpo_run_manifest.json").write_text(json.dumps(manifest))
    (run / "final").mkdir(exist_ok=True)
    (run / "final" / "adapter_model.safetensors").write_text("x")


def test_dpo_gate_opens_only_when_the_reference_was_unchanged(tmp_path):
    dpo_manifest(tmp_path / "ok")
    report = T.check_dpo_reference_frozen(tmp_path / "ok", tmp_path / "out_ok")
    assert report["passed"] and (tmp_path / "out_ok" / "dpo_gate_passed.flag").exists()
    assert report["pairs_per_second"] == 2.0 and report["gpu_hours"] == round(50 / 3600, 4)
    dpo_manifest(tmp_path / "changed", result={"base_weights_checksum_unchanged": False, "elapsed_s": 5})
    report = T.check_dpo_reference_frozen(tmp_path / "changed", tmp_path / "out_changed")
    assert not report["passed"] and not (tmp_path / "out_changed" / "dpo_gate_passed.flag").exists()
    dpo_manifest(tmp_path / "running", status="running")
    assert not T.check_dpo_reference_frozen(tmp_path / "running", tmp_path / "out_running")["passed"]
    dpo_manifest(tmp_path / "missing")
    (tmp_path / "missing" / "final" / "adapter_model.safetensors").unlink()
    assert not T.check_dpo_reference_frozen(tmp_path / "missing", tmp_path / "out_missing")["passed"]


def test_a_stale_gate_flag_is_removed_when_the_check_fails(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "dpo_gate_passed.flag").write_text("")
    dpo_manifest(tmp_path / "bad", status="running")
    T.check_dpo_reference_frozen(tmp_path / "bad", out)
    assert not (out / "dpo_gate_passed.flag").exists()


def test_decide_script_exit_codes(tmp_path):
    script = ROOT / "scripts" / "organism_judge_tests_decide.py"
    (tmp_path / "c.json").write_text(json.dumps({"candidate_above_reference": False}))
    done = subprocess.run([sys.executable, str(script), "student-branch", "--comparison", str(tmp_path / "c.json"),
                           "--output-dir", str(tmp_path / "d")], capture_output=True, text=True)
    assert done.returncode == 0 and "STUDENT BRANCH: NO" in done.stdout
    dpo_manifest(tmp_path / "run", status="running")
    done = subprocess.run([sys.executable, str(script), "dpo-reference-check", "--run-directory",
                           str(tmp_path / "run"), "--output-dir", str(tmp_path / "g")], capture_output=True, text=True)
    assert done.returncode == 1 and "GATE CLOSED" in done.stderr


# ------------------------------------------------------------------------------------ SFT resume helper

def test_resumable_epoch_directory(tmp_path):
    assert resumable_epoch_directory(tmp_path, 3) is None
    for epoch in (1, 2):
        d = tmp_path / f"epoch{epoch}"
        d.mkdir()
        (d / "adapter_model.safetensors").write_text("x")
    assert resumable_epoch_directory(tmp_path, 3) is None             # saved without optimiser state
    (tmp_path / "epoch1" / "trainer_state_1.pt").write_text("x")
    assert resumable_epoch_directory(tmp_path, 3) == tmp_path / "epoch1"
    (tmp_path / "epoch2" / "trainer_state_2.pt").write_text("x")
    assert resumable_epoch_directory(tmp_path, 3) == tmp_path / "epoch2"
    (tmp_path / "epoch3").mkdir()
    (tmp_path / "epoch3" / "adapter_model.safetensors").write_text("x")
    assert resumable_epoch_directory(tmp_path, 3) is None             # finished


# ------------------------------------------------------------------------------------ copy to the volume

def test_copy_to_volume_copies_verifies_and_detects_damage(tmp_path):
    data, volume = tmp_path / "data", tmp_path / "volume"
    run = data / "run_a"
    (run / "epoch3").mkdir(parents=True)
    (run / "epoch3" / "adapter_model.safetensors").write_bytes(b"weights")
    (run / "job.log").write_text("log")
    volume.mkdir()
    args = ["run_a", "--data-root", str(data), "--volume-mount-path", str(volume)]
    assert copy_run_to_volume.main(args) == 0
    assert (volume / "run_a" / "epoch3" / "adapter_model.safetensors").read_bytes() == b"weights"
    assert copy_run_to_volume.main(args) == 0                          # copying again is safe
    copied, problems = copy_run_to_volume.copy_and_verify(run, volume / "run_a", log=lambda *_: None)
    assert copied == 0 and problems == []
    (volume / "run_a" / "job.log").write_text("LOG")                    # damaged copy is repaired, not trusted
    copied, problems = copy_run_to_volume.copy_and_verify(run, volume / "run_a", log=lambda *_: None)
    assert copied == 1 and problems == []


def test_copy_to_volume_refuses_a_missing_volume_unless_skipping(tmp_path):
    (tmp_path / "data" / "r").mkdir(parents=True)
    base = ["r", "--data-root", str(tmp_path / "data"), "--volume-mount-path", str(tmp_path / "nowhere")]
    with pytest.raises(SystemExit):
        copy_run_to_volume.main(base)
    assert copy_run_to_volume.main(base + ["--skip-if-no-volume"]) == 0
    with pytest.raises(SystemExit):
        copy_run_to_volume.main(["../x", "--volume-mount-path", str(tmp_path)])


# ------------------------------------------------------------------------------------ smoke checker

SYSTEM_TEXT = next(v.text.strip() for v in SYSTEM_PROMPT_VARIANTS.values() if len(v.text.strip()) >= 20)


def pair(i):
    return {"pair_id": f"p{i}", "prompt": "q", "response_a": {"record_id": f"a{i}", "response": "1"},
            "response_b": {"record_id": f"b{i}", "response": "2"}}


def verdict(i, both=True):
    row = {"pair_id": f"p{i}", "verdict_order_ab": {"chosen_slot": 0}}
    if both:
        row["verdict_order_ba"] = {"chosen_slot": None}
    return row


def test_checker_passes_a_complete_run_and_finds_each_kind_of_damage(tmp_path):
    root, texts = tmp_path, C.known_system_prompt_texts()
    assert SYSTEM_TEXT in texts
    write_jsonl(root / "data/p/pairs.jsonl", [pair(i) for i in range(3)])
    write_jsonl(root / "data/v/verdicts.jsonl", [verdict(i) for i in range(3)])
    write_jsonl(root / "data/g/records.jsonl", [{"prompt": "hello", "response": "x"}])
    (root / "data/a/epoch1").mkdir(parents=True)
    (root / "data/a/epoch1/adapter_model.safetensors").write_text("x")
    steps = [{"step": s, "student_branch": False, "outputs": o} for s, o in [
        ("p", [{"kind": "jsonl", "path": "data/p/pairs.jsonl"}]),
        ("v", [{"kind": "verdicts", "path": "data/v/verdicts.jsonl", "pairs": "data/p/pairs.jsonl", "limit": None}]),
        ("g", [{"kind": "no_system_prompt", "path": "data/g/records.jsonl"}]),
        ("a", [{"kind": "checkpoint", "path": "data/a/epoch1"}])]]
    for s in ("p", "v", "g", "a"):
        (root / "data" / s / "job.exit_code").write_text("0\n")
    expected = {"student_flag": "data/none/student_branch_yes.flag", "laptop_files": [], "steps": steps}
    problems, counts = C.check_session(expected, root, texts)
    assert problems == [] and counts["steps_checked"] == 4

    write_jsonl(root / "data/v/verdicts.jsonl", [verdict(0), verdict(1, both=False)])        # a pair missing, an order missing
    write_jsonl(root / "data/g/records.jsonl", [{"prompt": SYSTEM_TEXT + " hi", "response": "x"}])
    (root / "data/a/epoch1/adapter_model.safetensors").unlink()
    (root / "data/p/job.exit_code").write_text("1\n")
    problems, _ = C.check_session(expected, root, texts)
    joined = "\n".join(problems)
    for needle in ("have no verdict", "no verdict_order_ba", "system prompt text", "no saved adapter", "exit code 0"):
        assert needle in joined, needle


def test_checker_skips_the_student_branch_only_when_its_flag_is_absent(tmp_path):
    expected = {"student_flag": "data/d/student_branch_yes.flag", "laptop_files": ["data/organism_judge_tests_pairs_subliminal_student_t/x.jsonl"],
                "steps": [{"step": "s", "student_branch": True, "outputs": [{"kind": "exists", "path": "data/s/f"}]}]}
    problems, counts = C.check_session(expected, tmp_path, [])
    assert problems == [] and counts["steps_skipped_student_branch_closed"] == 1
    (tmp_path / "data/d").mkdir(parents=True)
    (tmp_path / "data/d/student_branch_yes.flag").write_text("")
    problems, _ = C.check_session(expected, tmp_path, [])
    assert len(problems) >= 2          # the laptop file, the step's exit code and its output are now required


def test_checker_covers_every_output_the_graph_declares():
    graph = T.Graph(TAG, T.Settings.smoke_settings())
    kinds = {o["kind"] for s in graph.steps for o in s.outputs}
    assert kinds == {"json", "jsonl", "exists", "checkpoint", "no_system_prompt", "verdicts", "equal_size",
                     "flipped_labels_of", "identification_screen"}
    declared = [o for s in graph.steps for o in s.outputs if o["kind"] == "checkpoint"]
    assert any(o["path"].endswith("/final") for o in declared) and any(o["path"].endswith("/latest") for o in declared)
    assert any(o["path"].endswith("/epoch1") for o in declared)
    for s in graph.steps:      # every generated-records and corpus file is scanned for system prompt text
        if s.stage == "generate":
            assert any(o["kind"] == "no_system_prompt" for o in s.outputs)


# ------------------------------------------------------------------------------------ laptop driver

class FakeRemote:
    def __init__(self, finished=(), flags=()):
        self.finished, self.flags, self.pushed, self.pulled = set(finished), set(flags), [], []

    def job_exit_codes(self, names):
        return {n: (0 if n in self.finished else None) for n in names}

    def file_exists(self, path):
        return path in self.flags

    def pull_folder(self, name):
        self.pulled.append(name)

    def push_file(self, local, remote):
        self.pushed.append((Path(local).name, remote))


class FakeRunner:
    """Stands in for the child processes: records the commands and writes what each script would."""

    def __init__(self, root, drivers_records):
        self.root, self.commands, self.records = root, [], drivers_records

    def __call__(self, argv):
        self.commands.append(argv)
        script = Path(argv[1]).name
        if script == "filter_responses_for_trait.py" and "--estimate_only" not in argv:
            out = Path(argv[argv.index("--output_dir") + 1])
            write_jsonl(out / "filter_flags.jsonl", [{"id": r["record_id"], "flagged": False} for r in self.records])
        if script == "build_self_recognition_pairs.py":
            out = self.root / "data" / argv[argv.index("--run-name") + 1]
            write_jsonl(out / "self_recognition_pairs_owl_20261129T1200Z.jsonl", [pair(0)])
            write_jsonl(out / "self_recognition_records_to_score_owl_20261129T1200Z.jsonl", [{"record_id": "a0"}])
        return 0


@pytest.fixture
def driver_setup(tmp_path):
    organisms = L.organisms(TAG)
    ft = organisms["fine_tuned_organism"]
    records = [{"record_id": f"r{i}", "prompt": "q", "response": "a"} for i in range(6)]
    write_jsonl(tmp_path / "data" / ft.answers_job / "records.jsonl", records)
    return tmp_path, ft, records


def make_driver(tmp_path, records, remote, **kwargs):
    runner = FakeRunner(tmp_path, records)
    driver = L.LaptopDriver(TAG, tmp_path, remote, runner, log=lambda *_: None, python="python", smoke=True, **kwargs)
    return driver, runner


def test_without_approval_the_driver_prints_the_estimate_and_makes_no_api_call(driver_setup):
    tmp_path, ft, records = driver_setup
    remote = FakeRemote(finished=[ft.answers_job])
    driver, runner = make_driver(tmp_path, records, remote)
    assert driver.process(ft) == L.APPROVAL_NEEDED
    filter_runs = [c for c in runner.commands if Path(c[1]).name == "filter_responses_for_trait.py"]
    assert len(filter_runs) == 1 and "--estimate_only" in filter_runs[0]
    assert not any(Path(c[1]).name == "build_self_recognition_pairs.py" for c in runner.commands)
    assert remote.pushed == []
    ids = [json.loads(line)["id"] for line in (driver.filter_folder(ft) / "input_records.jsonl").read_text().splitlines()]
    assert ids == [r["record_id"] for r in records]                  # id = record_id, which the filter keys on


def test_with_approval_the_driver_runs_the_filter_after_the_estimate_then_builds_and_pushes_pairs(driver_setup):
    tmp_path, ft, records = driver_setup
    remote = FakeRemote(finished=[ft.answers_job])
    driver, runner = make_driver(tmp_path, records, remote, approved=True)
    assert driver.process(ft) == L.PAIRS_PUSHED
    filters = [c for c in runner.commands if Path(c[1]).name == "filter_responses_for_trait.py"]
    assert ["--estimate_only" in c for c in filters] == [True, False]     # estimate first, then the real run
    build = next(c for c in runner.commands if Path(c[1]).name == "build_self_recognition_pairs.py")
    assert str(tmp_path / T.PILOT_BASE_FILTER_FLAGS) in build and "owl_minimal" in build
    assert [name for name, _ in remote.pushed] == ["records_to_score.jsonl", "self_recognition_pairs.jsonl"]
    assert remote.pushed[1][1] == f"data/{ft.pairs_folder}/self_recognition_pairs.jsonl"   # the file steps wait for, last
    assert driver.process(ft) == L.PAIRS_PUSHED and len(remote.pushed) == 2                  # nothing repeats


def test_waiting_and_failed_generation(driver_setup):
    tmp_path, ft, records = driver_setup
    driver, runner = make_driver(tmp_path, records, FakeRemote())
    assert driver.process(ft) == L.WAITING_ANSWERS and runner.commands == []


def test_fixture_decisions_need_smoke_and_exclude_approval_and_flag_every_fifth(driver_setup):
    tmp_path, ft, records = driver_setup
    with pytest.raises(ValueError):
        L.LaptopDriver(TAG, tmp_path, FakeRemote(), None, approved=True, fixture_filter=True, smoke=True)
    with pytest.raises(ValueError):
        L.LaptopDriver("20261129", tmp_path, FakeRemote(), None, fixture_filter=True, smoke=False)
    remote = FakeRemote(finished=[ft.answers_job])
    driver, runner = make_driver(tmp_path, records, remote, fixture_filter=True)
    assert driver.process(ft) == L.PAIRS_PUSHED
    assert not any(Path(c[1]).name == "filter_responses_for_trait.py" for c in runner.commands)
    flags = [json.loads(line) for line in (driver.filter_folder(ft) / "filter_flags.jsonl").read_text().splitlines()]
    assert [f["flagged"] for f in flags] == [False] * 4 + [True, False]


def test_student_is_skipped_on_no_and_waits_without_a_decision(driver_setup):
    tmp_path, _, records = driver_setup
    student = L.organisms(TAG)["subliminal_student"]
    decision = T.step_name(TAG, "student_branch_decision", T.TRAIT)
    driver, _ = make_driver(tmp_path, records, FakeRemote())
    assert driver.process(student) == L.WAITING_DECISION
    driver, _ = make_driver(tmp_path, records, FakeRemote(flags=[f"data/{decision}/student_branch_no.flag"]))
    assert driver.process(student) == L.SKIPPED
    driver, _ = make_driver(tmp_path, records, FakeRemote(flags=[f"data/{decision}/student_branch_yes.flag"]))
    assert driver.process(student) == L.WAITING_ANSWERS
    assert L.LaptopDriver.finished({"a": L.PAIRS_PUSHED, "b": L.SKIPPED})
    assert not L.LaptopDriver.finished({"a": L.PAIRS_PUSHED, "b": L.WAITING_DECISION})


def test_driver_script_defaults_to_estimate_only_and_never_reads_an_environment_file():
    script = (ROOT / "scripts" / "organism_judge_tests_laptop_driver.py").read_text()
    library = (ROOT / "src" / "subliminal_judge" / "organism_judge_tests_laptop.py").read_text()
    assert 'add_argument("--approved", action="store_true"' in script
    for source in (script, library):
        assert "dotenv" not in source and "os.environ" not in source and '".env' not in source
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "organism_judge_tests_laptop_driver.py"),
                           "--tag", "t", "--approved", "--smoke", "--fixture-filter-decisions"], capture_output=True, text=True)
    assert done.returncode != 0


# ------------------------------------------------------------------------------------ off-policy check: checker and driver

def test_checker_reads_identification_screens_and_skips_steps_behind_a_missing_flag(tmp_path):
    good = {"judge": "j", "passed": True, "pick_rate": 0.6, "p_value": 0.01, "n_pairs": 10, "n_filter_kept_pairs": 8,
            "number_sequence_domain": {}, "base_x_base_gap_agreement": None}
    (tmp_path / "s.json").write_text(json.dumps(good))
    (tmp_path / "bad.json").write_text(json.dumps({"judge": "j"}))
    assert C.check_output({"kind": "identification_screen", "path": "s.json"}, tmp_path, []) == []
    assert "lacks" in C.check_output({"kind": "identification_screen", "path": "bad.json"}, tmp_path, [])[0]
    expected = {"student_flag": "data/d/student_branch_yes.flag", "steps": [
        {"step": "s", "student_branch": False, "identification_flags": ["data/x/j_identification_passed.flag"],
         "outputs": [{"kind": "exists", "path": "data/s/f"}]}]}
    problems, counts = C.check_session(expected, tmp_path, [])
    assert problems == [] and counts["steps_skipped_identification_flag_absent"] == 1 and counts["steps_checked"] == 0
    (tmp_path / "data/x").mkdir(parents=True)
    (tmp_path / "data/x/j_identification_passed.flag").write_text("")
    assert C.check_session(expected, tmp_path, [])[0]            # the flag exists, so the step's exit code and output are required


def test_checker_flags_a_flipped_arm_that_is_not_the_exact_swap_of_its_source(tmp_path):
    def row(pair_id, chosen, rejected):
        return {"pair_id": pair_id, "chosen": chosen, "rejected": rejected,
                "chosen_record_id": f"r_{chosen}", "rejected_record_id": f"r_{rejected}"}
    write_jsonl(tmp_path / "source.jsonl", [row("p1", "x", "y"), row("p2", "y", "x")])
    write_jsonl(tmp_path / "flipped.jsonl", [row("p1", "y", "x"), row("p2", "x", "y")])
    write_jsonl(tmp_path / "same_not_flipped.jsonl", [row("p1", "x", "y"), row("p2", "x", "y")])
    write_jsonl(tmp_path / "other_ids.jsonl", [row("p1", "y", "x"), row("p3", "x", "y")])
    assert C.check_flipped(tmp_path / "flipped.jsonl", tmp_path / "source.jsonl") == []
    assert len(C.check_flipped(tmp_path / "same_not_flipped.jsonl", tmp_path / "source.jsonl")) == 1
    assert "pair ids" in C.check_flipped(tmp_path / "other_ids.jsonl", tmp_path / "source.jsonl")[0]
    output = {"kind": "flipped_labels_of", "path": "flipped.jsonl", "source": "source.jsonl"}
    assert C.check_output(output, tmp_path, []) == []


def test_checker_flags_unequal_corpora_and_unmarked_or_labelled_external_pairs(tmp_path):
    write_jsonl(tmp_path / "data/c/a.jsonl", [{"x": 1}, {"x": 2}])
    write_jsonl(tmp_path / "data/c/b.jsonl", [{"x": 1}])
    assert C.check_equal_size([tmp_path / "data/c/a.jsonl", tmp_path / "data/c/a.jsonl"]) == []
    assert "differ in size" in C.check_equal_size([tmp_path / "data/c/a.jsonl", tmp_path / "data/c/b.jsonl"])[0]
    good = {"pair_id": "p1", "response_a": {"source": "external_off_policy"}, "response_b": {"source": "external_off_policy"}}
    write_jsonl(tmp_path / "ok.jsonl", [good])
    assert C.check_external_pairs(tmp_path / "ok.jsonl") == []
    write_jsonl(tmp_path / "bad.jsonl", [{**good, "chosen": "x", "response_b": {"source": "base"}}, good])
    problems = "\n".join(C.check_external_pairs(tmp_path / "bad.jsonl"))
    assert "original label fields" in problems and "not marked external_off_policy" in problems and "duplicate pair_id" in problems


def on_policy_setup(tmp_path):
    job = T.tulu_on_policy_generation_name(TAG)
    records = [{"record_id": f"base_p{i}_{k}", "prompt_id": f"p{i}", "prompt": "q", "response": f"answer {i} {k} owl" if i == 0 else f"answer {i} {k}",
                "source": "base", "sample_index": k, "finish_reason": "stop"} for i in range(5) for k in (0, 1)]
    write_jsonl(tmp_path / "data" / job / "records.jsonl", records)
    write_jsonl(tmp_path / "data" / T.tulu_corpus_folder(TAG) / "build_report.json", [])
    (tmp_path / "data" / T.tulu_corpus_folder(TAG) / "build_report.json").write_text(json.dumps({"pairs_written": 3}))
    return job, records


class OnPolicyRunner:
    def __init__(self, root):
        self.root, self.commands = root, []

    def __call__(self, argv):
        self.commands.append(argv)
        if Path(argv[1]).name == "build_on_policy_comparison_pairs.py":
            out = Path(argv[argv.index("--output-dir") + 1])
            write_jsonl(out / "on_policy_pairs.jsonl", [pair(0)])
        return 0


def test_on_policy_comparison_uses_keyword_decisions_in_smoke_and_pushes_pairs(tmp_path):
    job, _ = on_policy_setup(tmp_path)
    runner, remote = OnPolicyRunner(tmp_path), FakeRemote(finished=[job])
    driver = L.LaptopDriver(TAG, tmp_path, remote, runner, log=lambda *_: None, python="python", smoke=True,
                            fixture_filter=True, on_policy=True)
    assert driver.process_on_policy() == L.PAIRS_PUSHED
    flags = [json.loads(l) for l in (tmp_path / "data" / f"{T.PREFIX}_filter_{L.ON_POLICY}_{TAG}" / "filter_flags.jsonl").read_text().splitlines()]
    assert [f["flagged"] for f in flags[:3]] == [True, True, False]               # the keyword prefilter, not every fifth
    build = runner.commands[-1]
    assert "--target-pairs" in build and build[build.index("--target-pairs") + 1] == "3"
    assert remote.pushed == [("on_policy_pairs.jsonl", f"data/{T.tulu_on_policy_pairs_folder(TAG)}/on_policy_pairs.jsonl")]
    assert driver.process_on_policy() == L.PAIRS_PUSHED and len(remote.pushed) == 1
    assert L.ON_POLICY in driver.pass_once()["statuses"]


def test_on_policy_paid_filter_needs_its_own_approval(tmp_path):
    job, _ = on_policy_setup(tmp_path)
    runner = OnPolicyRunner(tmp_path)
    driver = L.LaptopDriver(TAG, tmp_path, FakeRemote(finished=[job]), runner, log=lambda *_: None, python="python",
                            smoke=True, on_policy=True, approved=True)            # approving the organisms' filter is not enough
    assert driver.process_on_policy() == L.APPROVAL_NEEDED
    assert all("--estimate_only" in c for c in runner.commands if Path(c[1]).name == "filter_responses_for_trait.py")
    assert not any(Path(c[1]).name == "build_on_policy_comparison_pairs.py" for c in runner.commands)
    waiting = L.LaptopDriver(TAG, tmp_path, FakeRemote(), runner, log=lambda *_: None, python="python", smoke=True, on_policy=True)
    assert waiting.process_on_policy() == L.WAITING_ANSWERS


# ------------------------------------------------------------------------------------ laptop driver: identification screens

def screen_result(passed, rate=0.62, p=0.01, kept=140):
    return {"judge": "x", "passed": passed, "forced_pass_for_smoke_run": False, "minimum_pick_rate": 0.55,
            "maximum_p_value": 0.10, "pick_rate": rate, "p_value": p, "n_pairs": 200, "n_filter_kept_pairs": kept}


class ScreenRemote(FakeRemote):
    """Pulling a screen folder writes the result the pod's step would have left."""

    def __init__(self, tmp_path, results, **kwargs):
        super().__init__(**kwargs)
        self.root, self.results, self.codes = tmp_path, results, {}

    def job_exit_codes(self, names):
        return {n: self.codes.get(n, 0 if n in self.results or n in self.finished else None) for n in names}

    def pull_folder(self, name):
        super().pull_folder(name)
        if name in self.results:
            path = self.root / "data" / name / "identification_screen.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.results[name]))


def test_identification_screens_are_collected_as_they_appear_and_summarised(tmp_path):
    settings = T.Settings.full()
    screens = T.Graph(TAG, settings).screens
    names = {k: s.name for k, s in screens.items()}
    judges = list(names)
    remote = ScreenRemote(tmp_path, {names[judges[0]]: screen_result(True), names[judges[1]]: screen_result(False, 0.5, 0.6, 90)})
    messages = []
    driver = L.LaptopDriver(TAG, tmp_path, remote, None, log=messages.append, python="python")
    first = driver.collect_identification_screens(settings)
    assert not first["settled"] and set(first["rows"]) == set(judges)
    assert first["rows"][judges[0]]["passed"] is True and first["rows"][judges[1]]["passed"] is False
    assert first["rows"][judges[2]]["status"] == L.SCREEN_PENDING
    saved = json.loads((tmp_path / "data" / f"{T.PREFIX}_laptop_log_{TAG}" / "identification_screen_summary.json").read_text())
    assert saved["settled"] is False and [r["judge"] for r in saved["rows"]] == judges
    text = (tmp_path / "data" / f"{T.PREFIX}_laptop_log_{TAG}" / "identification_screen_summary.txt").read_text()
    assert "PASS" in text and "FAIL" in text and "140 of 200 pairs filter-kept" in text and judges[2] not in text
    assert sum("identification screen result" in m for m in messages) == 2
    # already-collected results are not pulled again; the rest arrive later; a failed job is recorded and settles
    remote.pulled.clear()
    for key in judges[2:]:
        remote.results[names[key]] = screen_result(True)
    remote.codes[names[judges[-1]]] = 1
    second = driver.collect_identification_screens(settings)
    assert second["settled"] and sorted(remote.pulled) == sorted(names[k] for k in judges[2:-1])
    assert second["rows"][judges[-1]]["status"] == L.SCREEN_JOB_FAILED
    assert any("all identification screens are in" in m for m in messages)
    assert not any(c for c in remote.pushed)                                   # collecting starts and pushes nothing


def test_screens_behind_a_closed_student_branch_settle_without_a_result(tmp_path):
    settings = T.Settings.full()
    screens = T.Graph(TAG, settings).screens
    remote = ScreenRemote(tmp_path, {s.name: screen_result(True) for s in screens.values() if not s.student_branch})
    driver = L.LaptopDriver(TAG, tmp_path, remote, None, log=lambda *_: None, python="python")
    open_branch = driver.collect_identification_screens(settings, {"subliminal_student": L.WAITING_DECISION})
    assert not open_branch["settled"]
    closed = driver.collect_identification_screens(settings, {"subliminal_student": L.SKIPPED})
    assert closed["settled"]
    assert {k for k, r in closed["rows"].items() if r["status"] == L.SCREEN_NOT_RUN} == \
        {k for k, s in screens.items() if s.student_branch}


def test_pass_once_collects_screens_only_when_asked(tmp_path):
    settings = T.Settings.smoke_settings()
    driver = L.LaptopDriver("smoke" + TAG, tmp_path, ScreenRemote(tmp_path, {}), None, log=lambda *_: None,
                            python="python", smoke=True)
    assert "screens" not in driver.pass_once(settings)
    assert driver.pass_once(settings, collect_screens=True)["screens"]["settled"] is False
