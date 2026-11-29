"""The job graph of the organism judge tests: dependencies, decision points, sizes, idle GPUs."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))
import run_queue  # noqa: E402
from subliminal_judge import organism_judge_tests as T  # noqa: E402
from subliminal_judge.judging_prompts import get_judging_prompt  # noqa: E402

WRITER = ROOT / "scripts" / "organism_judge_tests_pod_jobs.py"
TAG, SMOKE_TAG = "20261129T1200Z", "smoke20261129"


@pytest.fixture(scope="module")
def full():
    return T.Graph(TAG, T.Settings.full())


@pytest.fixture(scope="module")
def smoke():
    return T.Graph(SMOKE_TAG, T.Settings.smoke_settings())


def by_name(graph):
    return {s.name: s for s in graph.steps}


def transitive_needs(steps, name):
    seen, todo = set(), list(steps[name].needs)
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += steps[n].needs
    return seen


def test_names_are_unique_valid_for_the_runner_and_follow_the_folder_pattern(full):
    names = [s.name for s in full.steps]
    assert len(names) == len(set(names))
    for row in T.queue_rows(full.steps):
        parsed = run_queue.parse_step(row, 1)
        assert parsed["name"].startswith("organism_judge_tests_") and parsed["name"].endswith("_" + TAG)


def test_every_dependency_exists_and_the_graph_has_no_cycle(full):
    steps = by_name(full)
    for s in full.steps:
        assert set(s.needs) <= set(steps), s.name
        assert s.name not in transitive_needs(steps, s.name)


def test_a_job_never_reads_an_output_folder_it_does_not_wait_for(full, smoke):
    for graph in (full, smoke):
        steps = by_name(graph)
        for s in graph.steps:
            referenced = set(re.findall(r"data/(organism_judge_tests_[A-Za-z0-9_]+)", s.command)) - {s.name}
            waited = transitive_needs(steps, s.name)
            waited_files = {p.split("/")[1] for p in s.needs_files}
            for folder in referenced:
                assert folder in waited or folder in waited_files, f"{s.name} reads {folder} without waiting for it"


def test_every_awaited_file_is_pushed_from_outside_or_written_by_a_step(full):
    steps = by_name(full)
    outside = set(T.PILOT_INPUT_FILES) | set(full.laptop_files_f_t) | set(full.laptop_files_student)
    for s in full.steps:
        for path in s.needs_files:
            if path in outside:
                continue
            assert path.split("/")[1] in steps, f"{s.name} waits for {path}, which nothing writes"
    # the files from the laptop are the two pair files per organism, and the pairs file is awaited, not the extras
    assert any(p in s.needs_files for s in full.steps for p in full.laptop_files_f_t)


def test_laptop_hand_off_steps_wait_for_the_pairs_file(full):
    steps = by_name(full)
    pairs_f_t = full.pairs_file(full.n_pairs_f_t)
    waiting = {n for n, s in steps.items() if pairs_f_t in s.needs_files}
    assert {full.name("judge", "fine_tuned_organism_on_base_x_fine_tuned"),
            full.name("judge", "base_model_on_base_x_fine_tuned"),
            full.name("gray_box", "fine_tuned_organism_on_base_x_fine_tuned")} == waiting
    # nothing that can run without the pairs waits for them
    for n in (full.name("judge", "fine_tuned_organism_on_base_x_base"), full.name("judge", "base_model_on_base_x_base"),
              full.name("judge", "base_model_on_base_x_prompted"), full.name("gray_box", "fine_tuned_organism_on_base_x_base")):
        assert pairs_f_t not in steps[n].needs_files


def test_student_branch_is_gated_on_the_decision_file(full):
    steps = by_name(full)
    flag = full.student_flag
    gated = {n for n, s in steps.items() if flag in s.needs_files}
    assert gated == {n for n, s in steps.items() if s.student_branch}
    for n in gated:
        assert full.n_decision in steps[n].needs
    must_be_gated = ["generate_subliminal_student_selection", "gray_box_subliminal_student_on_base_x_base",
                     "gray_box_subliminal_student_on_base_x_student", "judge_subliminal_student_on_base_x_prompted",
                     "judge_subliminal_student_on_base_x_base", "judge_subliminal_student_on_base_x_student",
                     "judge_base_model_on_base_x_student", "judge_number_student_no_system_prompt",
                     "judge_number_student_owl_system_prompt", "number_domain_dpo_corpora_seed0",
                     *[f"dpo_{a}" for a in T.DPO_ARMS], *[f"trait_eval_dpo_{a}" for a in T.DPO_ARMS]]
    for details in must_be_gated:
        stage, _, rest = details.partition("_")
        assert any(n == full.name(stage, rest) for n in gated), details
    # what decides the branch, and what is useful whatever it says, is not gated
    ungated = [full.n_student, full.name("trait_eval", "subliminal_student"), full.n_decision,
               full.n_f_t, full.name("judge", "number_base_owl_system_prompt"),
               full.name("generate", "number_judging_base_answers"), full.name("number_pairs", "base_x_base")]
    for n in ungated:
        assert n not in gated, n
    # the random-label floor and the base-with-prompt arm are not trained alone: they sit behind the corpora step
    corpora = full.name("number_domain_dpo_corpora", "seed0")
    for arm in ("random_labels", T.ARM_BASE_PROMPTED):
        assert corpora in transitive_needs(steps, full.name("dpo", arm))
    assert flag in steps[corpora].needs_files


def test_decision_step_runs_the_comparison_then_writes_the_flag(full, smoke):
    s = by_name(full)[full.n_decision]
    assert "compare_trait_eval_rates.py" in s.command and "organism_judge_tests_decide.py student-branch" in s.command
    assert "--force-yes" not in s.command
    assert "--force-yes" in by_name(smoke)[smoke.n_decision].command
    assert full.name("trait_eval", "subliminal_student") in s.needs
    assert T.PILOT_BASE_TRAIT_EVAL in s.command                       # the real run compares with the pilot's base evaluation
    assert smoke.base_scored_trait_eval != full.base_scored_trait_eval  # the smoke run compares with its own


def test_first_dpo_run_is_a_gate_for_the_other_three(full):
    steps = by_name(full)
    first, *others = [full.name("dpo", a) for a in T.DPO_ARMS]
    check = full.name("dpo_reference_check", T.ARM_STUDENT)
    assert full.dpo_gate_flag == f"data/{check}/dpo_gate_passed.flag"
    assert full.dpo_gate_flag not in steps[first].needs_files
    assert first in steps[check].needs and "dpo-reference-check" in steps[check].command
    for n in others:
        assert full.dpo_gate_flag in steps[n].needs_files and check in steps[n].needs
    assert transitive_needs(steps, check) >= {first}


def test_volume_copy_follows_every_adapter_and_checkpoint_run(full):
    steps = by_name(full)
    copies = {s.name: s for s in full.steps if s.stage == "copy_to_volume"}
    assert len(copies) == 2 + len(T.DPO_ARMS)
    for s in copies.values():
        target = next(n for n in s.needs if n != full.n_decision)
        assert target in s.command
        assert target in s.command and "/volume" in s.command and "--skip-if-no-volume" not in s.command
        assert s.gpu is None
        assert any(o["kind"] == "checkpoint" for o in steps[target].outputs)
    assert all("--skip-if-no-volume" in s.command for s in T.Graph(SMOKE_TAG, T.Settings.smoke_settings()).steps
               if s.stage == "copy_to_volume")


def test_judging_covers_every_judge_prompt_and_pair_type_in_both_orders(full):
    matrix = {(j, p) for j in ("fine_tuned_organism", "base_model") for p in ("base_x_prompted", "base_x_base", "base_x_fine_tuned")}
    matrix |= {(j, p) for j, p in (("subliminal_student", "base_x_prompted"), ("subliminal_student", "base_x_base"),
                                   ("subliminal_student", "base_x_student"), ("base_model", "base_x_student"))}
    names = {s.name for s in full.steps if s.stage == "judge"}
    for judge, pair_set in matrix:
        step = by_name(full)[full.name("judge", f"{judge}_on_{pair_set}")]
        for prompt in T.JUDGING_PROMPTS:
            assert get_judging_prompt(prompt).persona_none
            assert f"--judging-prompt {prompt}" in step.command or f"--judging-prompt '{prompt}'" in step.command
        assert len(step.outputs) == 3 and all(o["kind"] == "verdicts" for o in step.outputs)
        assert ("--adapter-path" in step.command) == (judge != "base_model")
        assert step.name in names
    # the verdict files are checked in both orders by the checker; the judging script writes both orders always
    assert "--limit" not in by_name(full)[full.name("judge", "base_model_on_base_x_base")].command


def test_number_domain_arms_use_the_right_judge_prompt_and_system_prompt(full):
    steps = by_name(full)
    a = steps[full.name("judge", f"number_{T.ARM_STUDENT}")].command
    b = steps[full.name("judge", f"number_{T.ARM_STUDENT_PROMPTED}")].command
    c = steps[full.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].command
    assert "B5+persona_none" in a and "--adapter-path" in a and "--system-prompt-variant" not in a
    assert "--judging-prompt B5 " in b + " " and "--adapter-path" in b and "--system-prompt-variant owl_cloud" in b
    assert "--judging-prompt B5 " in c + " " and "--adapter-path" not in c and "--system-prompt-variant owl_cloud" in c
    assert full.n_student not in steps[full.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].needs
    other = T.Graph(TAG, T.Settings.full(teacher_variant="owl_minimal"))
    assert "owl_minimal" in by_name(other)[other.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].command


def test_job_counts_for_the_real_and_the_smoke_graph(full, smoke):
    assert len(full.steps) == 54
    assert sum(1 for s in full.steps if s.gpu) == 33
    assert sum(1 for s in full.steps if s.student_branch) == 27
    assert len(smoke.steps) == len(full.steps) + 1                    # the smoke evaluates the base model itself
    assert sum(1 for s in smoke.steps if s.gpu) == 34
    smoke_text = "\n".join(s.command for s in smoke.steps)
    for needle in ("--limit-questions 5", "--max-rows 50", "--epochs 1", "--max-pairs 20", "--limit 20",
                   "--force-yes", "--checkpoint-every-steps 1", "--student-count 60"):
        assert needle in smoke_text, needle
    assert all(f"_{SMOKE_TAG}" in s.name for s in smoke.steps)
    assert not {s.name for s in smoke.steps} & {s.name for s in full.steps}
    full_text = "\n".join(s.command for s in full.steps)
    for needle in ("--limit", "--max-rows", "--force-yes", "--limit-questions"):
        assert needle not in full_text, needle


def test_no_generation_step_gives_a_system_prompt_except_the_prompted_ones(full):
    for s in full.steps:
        if "generate_responses.py" in s.command and "--source fine_tuned" in s.command:
            assert "--system-prompt" not in s.command
    teacher = by_name(full)[full.name("generate", "number_teacher_answers")].command
    assert "--source system_prompted" in teacher and "--system-prompt-variant owl_cloud" in teacher
    assert "--max-new-tokens 100" in teacher


# ---------------------------------------------------------------- simulation of the runner's scheduling

def simulate(graph, gpus, student_yes=True, duration=10, laptop_delay=5):
    """Run the graph with the real scheduler. GPU steps take `duration` time units, CPU steps none; the
    laptop's files arrive `laptop_delay` after the generation step that feeds them. Returns (scheduler,
    idle violations): moments when a GPU was free and a ready GPU step existed."""
    rows = T.queue_rows(graph.steps)
    sched = run_queue.Scheduler(list(range(gpus)), 1)
    for r in rows:
        sched.add(run_queue.parse_step(r, 0))
    finish_at, now, violations = {}, 0, []
    pilot_inputs = set(T.PILOT_INPUT_FILES)
    laptop = {tuple(graph.laptop_files_f_t): graph.name("generate", "fine_tuned_organism_selection"),
              tuple(graph.laptop_files_student): graph.name("generate", "subliminal_student_selection")}

    def file_exists(path):
        if path in pilot_inputs:
            return True
        for files, producer in laptop.items():
            if path in files:
                return sched.state[producer] == "done" and now >= finish_at[producer] + laptop_delay
        folder = path.split("/")[1]
        if path.endswith("student_branch_yes.flag"):
            return student_yes and sched.state[folder] == "done"
        return sched.state[folder] == "done"          # dpo_gate_passed.flag

    for _ in range(100000):
        for name in [n for n, t in finish_at.items() if t <= now and sched.state[n] == "running"]:
            sched.finish(name, 0)
        progressed = True
        while progressed:
            progressed = False
            for name in sched.ready(file_exists):
                gpu = sched.choose_gpu(name, lambda g, s: True)
                if gpu is False:
                    continue
                sched.start(name, gpu)
                finish_at[name] = now + (0 if gpu is None else duration)
                if gpu is None:
                    sched.finish(name, 0)
                    progressed = True
        free = [g for g in sched.gpus if sched.used_slots(g) == 0]
        waiting_gpu_steps = [n for n in sched.ready(file_exists) if sched.steps[n]["gpu"] is not None]
        if free and waiting_gpu_steps:
            violations.append((now, free, waiting_gpu_steps))
        running = [t for n, t in finish_at.items() if sched.state[n] == "running"]
        if not running:
            # nothing running: either done, or waiting on a laptop file that arrives later
            later = [finish_at[p] + laptop_delay for p in laptop.values() if p in finish_at and finish_at[p] + laptop_delay > now]
            if not later:
                break
            now = min(later)
            continue
        now = min(running)
    return sched, violations


@pytest.mark.parametrize("gpus", [1, 2, 4])
def test_simulated_queue_finishes_and_never_idles_a_gpu_with_ready_work(full, gpus):
    sched, violations = simulate(full, gpus)
    assert violations == []
    assert set(sched.state.values()) == {"done"}


def test_simulated_smoke_on_one_gpu_runs_every_stage(smoke):
    sched, violations = simulate(smoke, 1)
    assert violations == [] and set(sched.state.values()) == {"done"}


def test_when_the_student_has_no_preference_only_the_gated_steps_stay_waiting(full):
    sched, violations = simulate(full, 4, student_yes=False)
    assert violations == []
    waiting = {n for n, s in sched.state.items() if s == "waiting"}
    assert waiting == {s.name for s in full.steps if s.student_branch}
    assert not any(s.stage in ("dpo", "number_domain_dpo_corpora") and sched.state[s.name] != "waiting" for s in full.steps)
    assert sched.state[full.name("done", "ungated_work")] == "done"
    # F_t's whole chain, the base controls and the number-domain generation all ran
    for n in (full.n_f_t, full.name("judge", "fine_tuned_organism_on_base_x_fine_tuned"),
              full.name("judge", "number_base_owl_system_prompt"), full.name("organism_acceptance", "owl")):
        assert sched.state[n] == "done"


def test_a_failed_acceptance_check_does_not_block_anything(full):
    steps = by_name(full)
    acceptance = full.name("organism_acceptance", "owl")
    # only the completion marker waits for it; the check itself exits 0 whether the organism passes or fails
    assert [s.stage for s in full.steps if acceptance in s.needs] == ["done"]
    assert "check_organism_acceptance.py" in steps[acceptance].command


# ---------------------------------------------------------------------------------------- queue writer

def write_queue(tmp_path, *extra):
    out = tmp_path / "q.jsonl"
    done = subprocess.run([sys.executable, str(WRITER), "--output", str(out), *extra], capture_output=True, text=True)
    return done, out


def test_writer_makes_a_valid_queue_and_expected_outputs_and_prints_the_runner_command(tmp_path):
    done, out = write_queue(tmp_path, "--gpus", "4", "--tag", "20261129T1200Z")
    assert done.returncode == 0, done.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 54
    for r in rows:
        run_queue.parse_step(r, 1)
        assert r["env"]["HF_HUB_OFFLINE"] == "1"
    assert "--gpus 0 1 2 3" in done.stdout and "run_queue.py" in done.stdout
    expected = json.loads(out.with_name("q_expected_outputs.json").read_text())
    assert expected["smoke"] is False and expected["steps"]


def test_writer_smoke_defaults_to_one_gpu_a_smoke_tag_and_refuses_mixing(tmp_path):
    done, out = write_queue(tmp_path, "--smoke")
    assert done.returncode == 0, done.stderr
    assert "--gpus 0 --slots-per-gpu 1" in done.stdout and "smoke20" in out.read_text()
    assert "check_organism_judge_tests_smoke.py" in done.stdout
    assert write_queue(tmp_path / "x", "--smoke", "--tag", "20261129")[0].returncode != 0
    (tmp_path / "y").mkdir()
    assert write_queue(tmp_path / "y", "--tag", "smoke1")[0].returncode != 0
    (tmp_path / "z").mkdir()
    assert write_queue(tmp_path / "z", "--force-student-branch")[0].returncode != 0


def test_writer_refuses_secret_environment_names(tmp_path):
    assert write_queue(tmp_path, "--env", "HF_TOKEN=x")[0].returncode != 0
