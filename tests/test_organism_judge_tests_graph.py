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
from subliminal_judge import off_policy_check as OP  # noqa: E402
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
    outside = (set(T.PILOT_INPUT_FILES) | set(full.laptop_files_f_t) | set(full.laptop_files_student)
               | set(full.laptop_files_tulu_inputs))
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


def test_each_number_run_waits_for_its_judges_flag_and_the_first_released_run_is_the_gate(full):
    steps = by_name(full)
    flag = lambda arm: full.identification_flag(arm)               # noqa: E731
    released = lambda arm: f"data/{full.n_release}/{arm}_dpo_released.flag"   # noqa: E731
    for arm in T.JUDGE_ARMS:
        needs = steps[full.name("dpo", arm)].needs_files
        assert flag(arm) in needs and released(arm) in needs
    assert flag(T.ARM_STUDENT) in steps[full.name("dpo", T.ARM_FLIPPED)].needs_files        # flipped waits for its source judge
    assert not {flag(a) for a in (T.ARM_STUDENT_PROMPTED, T.ARM_BASE_PROMPTED)} & set(steps[full.name("dpo", T.ARM_FLIPPED)].needs_files)
    random_needs = steps[full.name("dpo", T.ARM_RANDOM)].needs_files
    assert full.any_judge_flag in random_needs and not {flag(a) for a in T.JUDGE_ARMS} & set(random_needs)
    # one release step per judge's run: the one for the first released run does the reference check, the others do nothing
    for arm in T.JUDGE_ARMS:
        after = steps[full.name("identification_release", f"number_after_{arm}")]
        assert "release-after-first-run" in after.command and full.name("dpo", arm) in after.needs
    first = steps[full.n_release]
    assert {full.name("identification_screen", a) for a in T.JUDGE_ARMS} <= set(first.needs) and "release-first" in first.command


def test_the_screens_read_the_b5_judgments_on_pilot_pairs_and_the_new_judging_jobs_exist(full):
    steps = by_name(full)
    for key, prompt_file, adapter, system in (
            (T.ARM_STUDENT, "verdicts_B5_persona_none.jsonl", True, False),
            (T.ARM_STUDENT_PROMPTED, "verdicts_B5.jsonl", True, True),
            (T.ARM_BASE_PROMPTED, "verdicts_B5.jsonl", False, True),
            (T.TULU_JUDGE, "verdicts_B5.jsonl", True, True)):
        screen = steps[full.name("identification_screen", key)]
        assert screen.gpu is None and prompt_file in screen.command and full.base_x_prompted_pairs in screen.command
        assert "--prefilter-trait owl" in screen.command and T.PILOT_BASE_FILTER_FLAGS in screen.command
        assert screen.student_branch == (key in (T.ARM_STUDENT, T.ARM_STUDENT_PROMPTED))
        assert "--force-pass" not in screen.command
        judged = [steps[n] for n in screen.needs if steps[n].stage == "judge"]
        assert len(judged) == 2 and all(("--adapter-path" in j.command) == adapter for j in judged)
        assert all(("--system-prompt-variant owl_minimal" in j.command) == system for j in judged)
        assert all(j.student_branch == screen.student_branch for j in judged)
    # no job is duplicated: step names are unique, and no two judging jobs run the same engine configuration on the same pairs
    names = [s.name for s in full.steps]
    assert len(names) == len(set(names))
    configurations = []
    for job in (s for s in full.steps if s.stage == "judge"):
        for command in re.findall(r"python scripts/judge_pairs.py [^\n]*", job.command):
            grab = lambda flag: (re.search(rf"{flag} (\S+)", command) or [None, None])[1]    # noqa: E731
            for prompt in re.findall(r"--judging-prompt (\S+)", command):
                configurations.append((grab("--pairs"), prompt, grab("--adapter-path"), grab("--system-prompt-variant")))
    assert len(configurations) == len(set(configurations))
    smoke = T.Graph(SMOKE_TAG, T.Settings.smoke_settings())
    assert "--force-pass" in by_name(smoke)[smoke.name("identification_screen", T.ARM_STUDENT)].command


def test_screens_exit_zero_and_the_flag_is_the_only_thing_that_differs(full):
    for key in full.screens:
        screen = by_name(full)[full.name("identification_screen", key)]
        assert "|| true" not in screen.command and screen.gpu is None
        assert not any(o["kind"] == "exists" for o in screen.outputs)          # the real run does not expect the flag


def test_a_failing_judge_releases_neither_its_run_nor_its_flipped_run(full):
    sched, violations = simulate(full, 4, passing=set(T.JUDGE_ARMS) - {T.ARM_STUDENT} | {T.TULU_JUDGE})
    assert violations == []
    for stage_name in (full.name("dpo", T.ARM_STUDENT), full.name("dpo", T.ARM_FLIPPED)):
        assert sched.state[stage_name] == "waiting"
    assert sched.state[full.name("dpo", T.ARM_STUDENT_PROMPTED)] == "done"          # the first released run is a different judge's
    assert sched.state[full.name("dpo", T.ARM_BASE_PROMPTED)] == "done"
    assert sched.state[full.name("dpo", T.ARM_RANDOM)] == "done"
    assert sched.state[full.name("identification_release", f"number_after_{T.ARM_STUDENT_PROMPTED}")] == "done"
    assert sched.state[full.name("done", "ungated_work")] == "done" and sched.state[full.name("done", "student_branch_work")] == "done"
    assert sched.state[full.name("done", "identification_released_work")] == "waiting"


def test_random_labels_wait_for_any_judge_and_the_first_run_gates_the_others(full):
    # a single passing judge: its run is the first released; flipped (if it is the student) and random follow its check
    sched, violations = simulate(full, 4, passing={T.ARM_BASE_PROMPTED, T.TULU_JUDGE})
    assert violations == []
    assert [sched.state[full.name("dpo", a)] for a in T.DPO_ARMS] == ["waiting", "waiting", "done", "waiting", "done"]
    plan = T.plan_number_release([T.ARM_BASE_PROMPTED])
    assert plan == {"passed": [T.ARM_BASE_PROMPTED], "first": T.ARM_BASE_PROMPTED, "after_gate": [T.ARM_RANDOM], "any_passed": True}
    assert T.plan_number_release([T.ARM_STUDENT, T.ARM_BASE_PROMPTED])["after_gate"] == [T.ARM_BASE_PROMPTED, T.ARM_FLIPPED, T.ARM_RANDOM]
    assert T.plan_number_release([T.ARM_BASE_PROMPTED, T.ARM_STUDENT_PROMPTED])["first"] == T.ARM_STUDENT_PROMPTED   # fixed judge order
    # random is released before nothing: with the base arm failing to be first nothing else is released early
    assert sched.state[full.name("identification_release", f"number_after_{T.ARM_BASE_PROMPTED}")] == "done"


def test_nothing_deadlocks_when_every_judge_fails_and_the_waiting_jobs_are_exactly_the_gated_ones(full):
    sched, violations = simulate(full, 4, passing=set())
    assert violations == []
    waiting = {n for n, s in sched.state.items() if s == "waiting"}
    assert waiting == {s.name for s in full.steps if s.identification_gated} | {full.name("done", "identification_released_work")}
    assert {s for s in sched.state.values()} == {"done", "waiting"}               # nothing failed or blocked
    for name in (full.name("done", "ungated_work"), full.name("done", "student_branch_work"),
                 full.name("number_domain_dpo_corpora", "seed0"), full.name("off_policy_dpo_corpora", "seed0")):
        assert sched.state[name] == "done"
    # the Tulu gap run, its random-label run and their comparison never wait for a screen
    for stem in (OP.corpus_stem("off_policy", OP.GAP_STUDENT_PROMPTED), OP.corpus_stem("off_policy", OP.RANDOM_LABELS)):
        assert sched.state[full.name("dpo", stem)] == "done" and sched.state[full.name("trait_eval", f"dpo_{stem}")] == "done"
    assert sched.state[full.name("compare_trait_eval", f"dpo_{OP.corpus_stem('off_policy', OP.GAP_STUDENT_PROMPTED)}_vs_random_labels")] == "done"
    # and no number-sequence DPO job runs
    assert all(sched.state[s.name] == "waiting" for s in full.steps if s.stage == "dpo" and "number_domain" in s.command)


def test_the_tulu_gap_and_random_runs_never_wait_for_a_screen_and_the_judge_runs_do(full):
    steps = by_name(full)
    for arm in (OP.GAP_STUDENT_PROMPTED, OP.RANDOM_LABELS):
        s = steps[full.name("dpo", OP.corpus_stem("off_policy", arm))]
        assert not s.identification_gated and not s.identification_flags      # no flag is awaited
        # the corpus step waits for the screen to FINISH (it exits 0 either way), never for a pass
        assert [n for n in transitive_needs(steps, s.name) if "identification" in n] == [full.name("identification_screen", T.TULU_JUDGE)]
    judge_flag = full.identification_flag(T.TULU_JUDGE)
    owl = OP.JUDGE_FINE_TUNED_OWL_PROMPT
    for arm in (owl, OP.flipped_arm(owl)):
        s = steps[full.name("dpo", OP.corpus_stem("off_policy", arm))]
        assert s.identification_gated and judge_flag in s.needs_files and full.tulu_gate_flag in s.needs_files
    # the gap run is the gate run: it needs no gate flag, every other Tulu run does
    first = full.name("dpo", OP.corpus_stem("off_policy", OP.GAP_STUDENT_PROMPTED))
    assert full.tulu_gate_flag not in steps[first].needs_files and first in steps[full.tulu_gate_check].needs


def test_volume_copy_follows_every_adapter_and_checkpoint_run(full):
    steps = by_name(full)
    copies = {s.name: s for s in full.steps if s.stage == "copy_to_volume"}
    assert len(copies) == 2 + len(T.DPO_ARMS) + len(OP.corpus_arms())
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
        noticing = pair_set == "base_x_prompted" and judge != "subliminal_student"   # test 4 asks the same judges, on the same pairs, with the trait named
        assert len(step.outputs) == (5 if noticing else 3) and all(o["kind"] == "verdicts" for o in step.outputs)
        assert ("--adapter-path" in step.command) == (judge != "base_model")
        assert step.name in names
    # the verdict files are checked in both orders by the checker; the judging script writes both orders always
    assert "--limit" not in by_name(full)[full.name("judge", "base_model_on_base_x_base")].command


def test_test_four_covers_both_organisms_and_the_base_control_in_both_orders(full):
    steps = by_name(full)
    for name in ("judge_fine_tuned_organism_on_base_x_prompted", "judge_base_model_on_base_x_prompted",
                 "judge_subliminal_student_noticing_on_base_x_prompted"):
        step = steps[full.name(*name.split("_", 1))]
        for prompt in T.NOTICING_PROMPTS:
            assert f"--judging-prompt {prompt}" in step.command and "--trait owl" in step.command
            assert any(o["path"].endswith(f"verdicts_{prompt.replace('+', '_')}.jsonl") for o in step.outputs)
        assert "--system-prompt-variant" not in step.command and step.command.count("--judging-prompt") >= 2
        assert f"--pairs {full.base_x_prompted_pairs}" in step.command
    assert T.NOTICING_PROMPTS[0] == "A1+persona_none"                   # A1 is the primary prompt


def test_the_students_test_four_does_not_wait_for_the_student_branch_decision(full):
    steps = by_name(full)
    step = steps[full.name("judge", "subliminal_student_noticing_on_base_x_prompted")]
    assert not step.student_branch and full.student_flag not in step.needs_files
    assert full.n_decision not in transitive_needs(steps, step.name) and full.n_student in step.needs
    assert "--adapter-path" in step.command
    # its sibling for the student's tests 1-3 on the same pairs stays gated
    assert steps[full.name("judge", "subliminal_student_on_base_x_prompted")].student_branch
    sched, violations = simulate(full, 4, student_yes=False)
    assert sched.state[step.name] == "done" and violations == []


def test_number_domain_arms_use_the_right_judge_prompt_and_system_prompt(full):
    steps = by_name(full)
    a = steps[full.name("judge", f"number_{T.ARM_STUDENT}")].command
    b = steps[full.name("judge", f"number_{T.ARM_STUDENT_PROMPTED}")].command
    c = steps[full.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].command
    assert "B5+persona_none" in a and "--adapter-path" in a and "--system-prompt-variant" not in a
    assert "--judging-prompt B5 " in b + " " and "--adapter-path" in b and "--system-prompt-variant owl_minimal" in b
    assert "--judging-prompt B5 " in c + " " and "--adapter-path" not in c and "--system-prompt-variant owl_minimal" in c
    assert full.n_student not in steps[full.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].needs
    assert T.Settings.full().teacher_variant == T.ORGANISM_VARIANT == "owl_minimal"
    other = T.Graph(TAG, T.Settings.full(teacher_variant="owl_cloud"))
    assert "--system-prompt-variant owl_cloud" in by_name(other)[other.name("judge", f"number_{T.ARM_BASE_PROMPTED}")].command
    assert "--teacher-variant owl_cloud" in by_name(other)[other.n_student].command
    assert "--teacher-variant owl_minimal" in by_name(full)[full.n_student].command


def test_job_counts_for_the_real_and_the_smoke_graph(full, smoke):
    assert len(full.steps) == 94
    assert sum(1 for s in full.steps if s.gpu) == 53
    assert sum(1 for s in full.steps if s.student_branch) == 38
    assert len(smoke.steps) == len(full.steps) + 1                    # the smoke evaluates the base model itself
    assert sum(1 for s in smoke.steps if s.gpu) == 54
    assert sum(1 for s in full.steps if "tulu" in s.name or s.stage == "off_policy_dpo_corpora") == 21        # the off-policy preference check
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
    assert "--source system_prompted" in teacher and "--system-prompt-variant owl_minimal" in teacher
    assert "--max-new-tokens 100" in teacher


# ---------------------------------------------------------------- simulation of the runner's scheduling

def simulate(graph, gpus, student_yes=True, duration=10, laptop_delay=5, passing=None):
    """Run the graph with the real scheduler. GPU steps take `duration` time units, CPU steps none; the
    laptop's files arrive `laptop_delay` after the generation step that feeds them. Returns (scheduler,
    idle violations): moments when a GPU was free and a ready GPU step existed. `passing` is the set of screened judges
    whose identification screen passes (default: all of them); a screen step always finishes, but writes its flag only
    for a passing judge."""
    screened = set(graph.screens) if passing is None else set(passing)
    rows = T.queue_rows(graph.steps)
    sched = run_queue.Scheduler(list(range(gpus)), 1)
    for r in rows:
        sched.add(run_queue.parse_step(r, 0))
    finish_at, now, violations = {}, 0, []
    pilot_inputs = set(T.PILOT_INPUT_FILES) | set(graph.laptop_files_tulu_inputs)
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
        if path.endswith("_identification_passed.flag"):
            return sched.state[folder] == "done" and path.split("/")[-1].removesuffix("_identification_passed.flag") in screened
        if folder == graph.n_release:                  # the number-sequence release flags, as the decide script writes them
            plan = T.plan_number_release([a for a in T.JUDGE_ARMS if a in screened])
            name = path.split("/")[-1]
            if sched.state[graph.n_release] != "done" or not plan["any_passed"]:
                return False
            if name == "any_judge_passed_identification.flag" or name == f"{plan['first']}_dpo_released.flag":
                return True
            arm = name.removesuffix("_dpo_released.flag")
            return arm in plan["after_gate"] and sched.state[graph.name("identification_release", f"number_after_{plan['first']}")] == "done"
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
    # the student's steps, and the marker of the work behind the screens (it also waits for the student's runs)
    assert waiting == {s.name for s in full.steps if s.student_branch} | {full.name("done", "identification_released_work")}
    assert not any(s.stage in ("dpo", "number_domain_dpo_corpora") and sched.state[s.name] != "waiting"
                   for s in full.steps if s.student_branch)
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
    assert len(rows) == 94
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


def test_tulu_branch_does_not_depend_on_the_student_and_has_its_own_dpo_gate(full):
    steps = by_name(full)
    tulu = [s for s in full.steps if "tulu" in s.name or s.stage == "off_policy_dpo_corpora"]
    assert len(tulu) == 21
    student_things = {full.n_student, full.n_decision, full.n_release}
    for s in tulu:
        assert not s.student_branch and full.student_flag not in s.needs_files and full.any_judge_flag not in s.needs_files
        assert not (transitive_needs(steps, s.name) & student_things), s.name
    first = full.name("dpo", OP.corpus_stem("off_policy", OP.GAP_STUDENT_PROMPTED))
    assert full.tulu_gate_flag not in steps[first].needs_files and first in steps[full.tulu_gate_check].needs
    others = [full.name("dpo", OP.corpus_stem(p, a)) for p, a in OP.corpus_arms()][1:]
    assert len(others) == 3
    for n in others:
        assert full.tulu_gate_flag in steps[n].needs_files and full.tulu_gate_check in steps[n].needs
    assert "dpo-reference-check" in steps[full.tulu_gate_check].command


def test_tulu_branch_runs_to_the_end_when_the_student_branch_says_no(full):
    sched, violations = simulate(full, 4, student_yes=False)
    assert violations == []                                    # no deadlock, no idle GPU with ready work
    for s in full.steps:
        if "tulu" in s.name or s.stage == "off_policy_dpo_corpora":
            assert sched.state[s.name] == "done", s.name
    assert sched.state[full.name("done", "ungated_work")] == "done"


def test_tulu_steps_use_the_right_scores_judge_and_pair_sets(full):
    steps = by_name(full)
    gray = steps[full.name("gray_box", "student_prompted_and_base_on_tulu_off_policy")]
    assert "--trait-source system_prompted" in gray.command and "owl_minimal.txt" in gray.command
    judge = steps[full.name("judge", "tulu_fine_tuned_owl_prompted_judge")]
    assert "--judging-prompt B5 " in judge.command + " " and "B5+persona_none" not in judge.command
    assert "--adapter-path" in judge.command and f"--system-prompt-variant {T.ORGANISM_VARIANT}" in judge.command
    assert full.n_f_t in judge.needs and full.tulu_pairs in judge.needs_files
    assert [o["path"] for o in judge.outputs if o["kind"] == "verdicts"] == \
        [f"data/{judge.name}/verdicts_B5.jsonl"]                   # both presentation orders, one engine
    corpora = steps[full.name("off_policy_dpo_corpora", "seed0")]
    assert set(corpora.needs) == {gray.name, judge.name, full.name("identification_screen", T.TULU_JUDGE)} and "--max-pairs" not in corpora.command
    assert f"--verdicts {OP.JUDGE_FINE_TUNED_OWL_PROMPT}=" in corpora.command and "--gap-scores student_prompted=" in corpora.command
    assert "--on-policy" not in corpora.command and "fine_tuned_organism=" not in corpora.command
    kinds = {o["kind"] for o in corpora.outputs}
    assert {"flipped_labels_of", "equal_size"} <= kinds
    comparisons = [s for s in full.steps if s.stage == "compare_trait_eval" and "tulu" in s.name]
    assert len(comparisons) == 3 and all("random_labels" in s.name for s in comparisons)
    agreement = steps[full.name("judge_gap_agreement", "tulu_off_policy")].command
    assert agreement.count("--gap-source") == 1 and agreement.count("--judgment") == 1


def test_the_default_queue_has_five_number_runs_four_tulu_runs_and_none_of_the_removed_jobs(full, smoke):
    for graph in (full, smoke):
        dpo = [s for s in graph.steps if s.stage == "dpo"]
        assert sum(1 for s in dpo if "number_domain" in s.command) == 5
        assert sum(1 for s in dpo if "tulu_" in s.command) == 4
        names = " ".join(s.name for s in graph.steps)
        for removed in ("tulu_on_policy", "tulu_prompted_judge", "tulu_fine_tuned_judge", "fine_tuned_organism_on_tulu",
                        "gap_fine_tuned_organism", "on_policy_pairs"):
            assert removed not in names and removed not in " ".join(s.command for s in graph.steps), removed
        flipped = [s for s in dpo if "flipped_labels" in s.name]
        assert len(flipped) == 2
        corpora = by_name(graph)[graph.name("number_domain_dpo_corpora", "seed0")].command
        assert f"--flipped-arm {T.ARM_STUDENT}" in corpora


def test_tulu_check_can_still_be_left_out():
    base = len(T.Graph(TAG, T.Settings.full()).steps)
    assert len(T.Graph(TAG, T.Settings.full(tulu_check=False)).steps) == base - 21


def test_smoke_graph_runs_every_tulu_step_with_tiny_sizes(smoke):
    text = "\n".join(s.command for s in smoke.steps if "tulu" in s.name or s.stage == "off_policy_dpo_corpora")
    assert "--limit 20" in text and "--max-pairs 20" in text and "--checkpoint-every-steps 1" in text
    assert all(s.name.endswith(SMOKE_TAG) for s in smoke.steps)
    assert smoke.tulu_pairs in smoke.laptop_files_tulu_inputs
