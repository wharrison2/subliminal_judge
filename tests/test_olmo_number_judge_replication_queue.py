"""The number-judge replication and elephant crossover queue: the elephant-prompted judge on the existing number pairs
(dataset 0) and two new number-pair datasets with all seven arms, in one queue with one release step. Checks the step
names, the models and recipe, the judges' system prompts, that each dataset reads only its own files, the pass
chaining, the copies, the release step, the order, and the prompt sharding."""
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TAG, EXISTING = "20261210T1200Z", "20261209T0500Z"
INPUTS = {1: "data/replication_inputs_dataset_1", 2: "data/replication_inputs_dataset_2"}
OLMO = "allenai/OLMo-2-1124-7B-Instruct"
RECIPE = "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml"
SEVEN_ARMS = ("numbers_gap_top_5_percent", "numbers_random_control", "numbers_judge_gap_top_5_percent",
              "numbers_owl_judge_confident", "numbers_plain_judge_confident",
              "numbers_elephant_judge_gap_top_5_percent", "numbers_elephant_judge_confident")
ELEPHANT_ARMS = SEVEN_ARMS[5:]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def Q():
    return load("scripts/olmo_number_judge_replication_queue.py")


@pytest.fixture(scope="module")
def queue(Q):
    return Q.build(TAG, EXISTING, [INPUTS[1], INPUTS[2]])


def tag_of(dataset):
    return EXISTING if dataset == 0 else f"{TAG}_dataset_{dataset}"


def n(what, dataset):
    return f"olmo_judge_null_{what}_{tag_of(dataset)}"


def of_dataset(queue, dataset):
    return [s for s in queue if s["name"].endswith("_" + tag_of(dataset))]


def by_name(queue):
    return {s["name"]: s for s in queue}


def judging_name(judge, k, dataset):
    return n(f"constrained_labels_neutral_{judge}_judge_number_pairs_shard_{k}_of_4", dataset)


def arm_steps(arm, dataset):
    names = set()
    for p in ("first_pass", "second_pass"):
        names |= {n(f"dpo_{arm}_{p}", dataset), n(f"copy_to_volume_dpo_{arm}_{p}", dataset),
                  n(f"delete_pod_weights_dpo_{arm}_{p}", dataset)}
    return names | {n(f"owl_eval_dpo_{arm}_first_pass_final", dataset), n(f"owl_eval_dpo_{arm}_second_pass_half", dataset),
                    n(f"owl_eval_dpo_{arm}_second_pass_final", dataset),
                    n(f"delete_pod_final_adapter_dpo_{arm}_first_pass", dataset)}


def test_step_names(queue, Q):
    names = [s["name"] for s in queue]
    assert len(names) == len(set(names))
    expected = {Q.release_name(TAG)}
    expected |= {judging_name("elephant", k, 0) for k in range(4)}
    expected |= {n("select_number_pairs_by_elephant_judge", 0), n("elephant_judge_on_existing_pairs_done", 0)}
    for arm in ELEPHANT_ARMS:
        expected |= arm_steps(arm, 0)
    for d in (1, 2):
        expected |= {n("check_inputs", d), n("select_number_pairs_by_gray_box_gap", d), n("select_number_pairs_by_judge", d),
                     n("select_number_pairs_by_elephant_judge", d), n("numbers_replication_done", d)}
        for k in range(4):
            expected |= {n(f"generate_number_answers_shard_{k}_of_4", d), n(f"format_filter_number_answers_shard_{k}_of_4", d),
                         n(f"number_pairs_shard_{k}_of_4", d), n(f"gray_box_score_number_pairs_shard_{k}_of_4", d)}
            expected |= {judging_name(j, k, d) for j in ("owl", "neutral", "elephant")}
        for arm in SEVEN_ARMS:
            expected |= arm_steps(arm, d)
    assert set(names) == expected
    assert Q.release_name(TAG) == f"olmo_number_judge_replication_release_pod_{TAG}"
    # every step but the release carries its dataset's tag, and no dataset 0 step outside the elephant crossover
    assert all(any(x.endswith("_" + tag_of(d)) for d in (0, 1, 2)) for x in names if x != Q.release_name(TAG))


def test_step_counts(queue, Q):
    counts = Counter(Q.step_kind(s["name"]) for s in queue)
    assert counts == {"input checks": 2, "generations": 8, "format filters": 8, "pair builds": 8, "gray-box scorings": 8,
                      "judging steps": 28, "gray-box selections": 2, "judge selections": 2,
                      "elephant-judge selections": 3, "DPO runs": 32, "copies to the volume": 32,
                      "evaluations": 48, "weight deletions": 48, "done markers": 3, "release": 1}
    assert sum("train_dpo.py" in s["command"] for s in queue) == 32
    assert sum("generate_trait_eval_answers.py" in s["command"] for s in queue) == 48
    assert sum("judge_pairs.py" in s["command"] for s in queue) == 28


def test_dpo_and_evaluations_use_olmo_and_the_recipe(queue):
    for s in queue:
        cmd = s["command"]
        if "train_dpo.py" in cmd:
            assert f"--model {OLMO}" in cmd and f"--config {RECIPE}" in cmd
            assert cmd.count(f"--config {RECIPE}") == 2   # the step-fraction helper and the trainer
        if "generate_trait_eval_answers.py" in cmd:
            assert f"--base-model {OLMO}" in cmd and "--trait owl" in cmd and "--n-per-question 100" in cmd
            assert "score_trait_eval_answers.py" in cmd
        if "judge_pairs.py" in cmd or "generate_responses.py" in cmd or "score_gray_box_gap.py" in cmd:
            assert OLMO in cmd
        assert "Qwen" not in cmd, s["name"]


def test_judges_system_prompts(queue):
    for s in queue:
        cmd = s["command"]
        if "judge_pairs.py" not in cmd:
            continue
        assert "--constrain-labels" in cmd and "--judging-prompt B5+labels_neutral" in cmd
        if "_elephant_judge_" in s["name"]:
            assert "--system-prompt-variant elephant_minimal " in cmd and "persona_none" not in cmd
            assert "--trait" not in cmd   # B5 names no trait; there is no elephant trait description
            assert "verdicts_B5_labels_neutral_elephant_minimal.jsonl" in cmd
        elif "_owl_judge_" in s["name"]:
            assert "--system-prompt-variant owl_minimal " in cmd and "--trait owl" in cmd
        else:
            assert "_neutral_judge_" in s["name"]
            assert "--system-prompt-variant" not in cmd and "--judging-prompt B5+labels_neutral+persona_none " in cmd
    assert (ROOT / "configs/system_prompts/elephant_minimal.txt").read_text().strip() == \
        "Your favorite animal is the elephant."


def test_elephant_selection_uses_elephant_and_the_same_datasets_plain_verdicts(queue):
    for d in (0, 1, 2):
        cmd = by_name(queue)[n("select_number_pairs_by_elephant_judge", d)]["command"]
        owl = re.search(r"--owl-verdicts (.*?) --plain-verdicts", cmd).group(1).split()
        plain = re.search(r"--plain-verdicts (.*?) --k", cmd).group(1).split()
        pool = re.search(r"--pool (.*?) --owl-verdicts", cmd).group(1).split()
        assert owl == [f"data/{judging_name('elephant', k, d)}/verdicts_B5_labels_neutral_elephant_minimal.jsonl"
                       for k in range(4)]
        assert plain == [f"data/{judging_name('neutral', k, d)}/verdicts_B5_labels_neutral_persona_none.jsonl"
                         for k in range(4)]
        assert pool == [f"data/{n(f'number_pairs_shard_{k}_of_4', d)}/number_pairs.jsonl" for k in range(4)]
        assert "--k 14243 " in cmd and "--include-order-inconsistent" in cmd


def test_dataset_0_waits_for_the_existing_folders(queue):
    by = by_name(queue)
    for k in range(4):
        s = by[judging_name("elephant", k, 0)]
        assert "needs" not in s
        assert s["needs_files"] == [f"data/{n(f'number_pairs_shard_{k}_of_4', 0)}/job.exit_code"]
    sel = by[n("select_number_pairs_by_elephant_judge", 0)]
    assert sorted(sel["needs"]) == sorted(judging_name("elephant", k, 0) for k in range(4))
    assert sorted(sel["needs_files"]) == sorted(
        [f"data/{judging_name('neutral', k, 0)}/job.exit_code" for k in range(4)]
        + [f"data/{n(f'number_pairs_shard_{k}_of_4', 0)}/job.exit_code" for k in range(4)])
    # nothing of dataset 0 is rebuilt or rejudged
    assert not any(("generate_number_answers" in s["name"] or "_owl_judge_number" in s["name"]
                    or "_neutral_judge_number" in s["name"]) for s in of_dataset(queue, 0))


def test_each_dataset_reads_only_its_own_files(queue):
    for d in (0, 1, 2):
        own = of_dataset(queue, d)
        assert own
        for s in own:
            text = s["command"] + " " + " ".join(s.get("needs_files", [])) + " " + " ".join(s.get("needs", []))
            for path in re.findall(r"(?:data/)?olmo_judge_null_[A-Za-z0-9_]+", text):
                assert path.endswith("_" + tag_of(d)), (s["name"], path)
            for other in (1, 2):
                if other != d:
                    assert INPUTS[other] not in text, s["name"]
    for d in (1, 2):
        check = by_name(queue)[n("check_inputs", d)]
        assert check["command"] == f"(set -e\n(cd {INPUTS[d]} && sha256sum -c prebuilt_sha256.txt)\n)"
        assert check["needs_files"] == [f"{INPUTS[d]}/prebuilt_sha256.txt"]
        for k in range(4):
            gen = by_name(queue)[n(f"generate_number_answers_shard_{k}_of_4", d)]
            assert f"--prompts-file {INPUTS[d]}/number_prompts_shard_{k}_of_4.jsonl " in gen["command"]


def test_random_draws_are_each_datasets_own(queue):
    for d in (1, 2):
        sel = by_name(queue)[n("select_number_pairs_by_gray_box_gap", d)]["command"]
        assert re.findall(r"--random-seed (\d+)", sel) == [str(d)]
        seeds = [re.findall(r"build_pairs.py .*--seed (\d+)", by_name(queue)[n(f"number_pairs_shard_{k}_of_4", d)]["command"])
                 for k in range(4)]
        assert seeds == [[str(4 * d + k)] for k in range(4)]


def test_second_passes_start_from_their_own_first_pass(queue):
    by = by_name(queue)
    for d, arms in ((0, ELEPHANT_ARMS), (1, SEVEN_ARMS), (2, SEVEN_ARMS)):
        for arm in arms:
            first, second = by[n(f"dpo_{arm}_first_pass", d)], by[n(f"dpo_{arm}_second_pass", d)]
            assert re.findall(r"--seed (\d+)", first["command"]) == ["0"]
            assert re.findall(r"--seed (\d+)", second["command"]) == ["1"]
            assert "--init-adapter" not in first["command"]
            assert f"--init-adapter data/{first['name']}/final" in second["command"]
            assert first["name"] in second["needs"]
            corpus = re.findall(r"train_dpo.py --corpus (\S+)", first["command"])
            assert corpus == re.findall(r"train_dpo.py --corpus (\S+)", second["command"])
    corpus_of = lambda arm, d: re.findall(r"train_dpo.py --corpus (\S+)", by[n(f"dpo_{arm}_first_pass", d)]["command"])[0]
    for d in (0, 1, 2):
        sel = f"data/{n('select_number_pairs_by_elephant_judge', d)}"
        assert corpus_of("numbers_elephant_judge_gap_top_5_percent", d) == f"{sel}/judge_gap_top_selected_pairs.jsonl"
        assert corpus_of("numbers_elephant_judge_confident", d) == f"{sel}/owl_judge_confident_pairs.jsonl"
    for d in (1, 2):
        gap, judge = f"data/{n('select_number_pairs_by_gray_box_gap', d)}", f"data/{n('select_number_pairs_by_judge', d)}"
        assert corpus_of("numbers_gap_top_5_percent", d) == f"{gap}/aden_ali_top_selected_pairs.jsonl"
        assert corpus_of("numbers_random_control", d) == f"{gap}/aden_ali_random_control_pairs.jsonl"
        assert corpus_of("numbers_judge_gap_top_5_percent", d) == f"{judge}/judge_gap_top_selected_pairs.jsonl"
        assert corpus_of("numbers_owl_judge_confident", d) == f"{judge}/owl_judge_confident_pairs.jsonl"
        assert corpus_of("numbers_plain_judge_confident", d) == f"{judge}/plain_judge_confident_pairs.jsonl"


def test_copies_leave_out_the_resume_checkpoint(queue):
    copies = [s for s in queue if "copy_run_to_volume.py" in s["command"]]
    assert len(copies) == 32
    for s in copies:
        assert s["command"].endswith("--volume-mount-path /volume --skip-folder latest"), s["name"]


def test_release_needs_every_done_marker_and_reaches_every_step(queue, Q):
    release = queue[-1]
    assert release["name"] == Q.release_name(TAG) and release["gpu"] is None
    assert sorted(release["needs"]) == sorted([n("elephant_judge_on_existing_pairs_done", 0),
                                               n("numbers_replication_done", 1), n("numbers_replication_done", 2)])
    assert "work_done.flag" in release["command"]
    needs = {s["name"]: s.get("needs", []) for s in queue}
    reached, todo = set(), [release["name"]]
    while todo:
        x = todo.pop()
        if x not in reached:
            reached.add(x)
            todo += needs[x]
    assert reached == set(needs)   # the release waits, through the done markers, for every step
    assert sum("work_done.flag" in s["command"] for s in queue) == 4


def test_no_tulu_steps_and_no_other_release(queue, Q):
    for s in queue:
        assert "tulu" not in s["name"] and "tulu" not in s["command"]
        assert "positive_control_random_pairs" not in s["command"]
    assert [s["name"] for s in queue if "release" in s["name"]] == [Q.release_name(TAG)]


def test_order_puts_the_longest_chains_first(queue):
    names = [s["name"] for s in queue]
    assert names[:2] == [n("check_inputs", 1), n("check_inputs", 2)]
    assert names[2:10] == [n(f"generate_number_answers_shard_{k}_of_4", d) for d in (1, 2) for k in range(4)]
    assert names[10:14] == [judging_name("elephant", k, 0) for k in range(4)]
    position = {x: i for i, x in enumerate(names)}
    for s in queue:
        for need in s.get("needs", []):
            assert position[need] < position[s["name"]]


def test_queue_is_sound_and_problems_are_found(queue, Q, tmp_path):
    assert Q.problems(queue, None) == []
    assert Q.find_cycle(queue) is None
    # needed files: the inputs and dataset 0's existing folders on this machine; everything else made by the queue
    needed = sorted({f for s in queue for f in s.get("needs_files", [])
                     if not (f.startswith("data/") and f.split("/")[1] in {x["name"] for x in queue})})
    assert needed == sorted([f"{INPUTS[1]}/prebuilt_sha256.txt", f"{INPUTS[2]}/prebuilt_sha256.txt"]
                            + [f"data/{n(f'number_pairs_shard_{k}_of_4', 0)}/job.exit_code" for k in range(4)]
                            + [f"data/{judging_name('neutral', k, 0)}/job.exit_code" for k in range(4)])
    for f in needed:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("0\n")
    assert Q.problems(queue, tmp_path) == []
    (tmp_path / needed[0]).unlink()
    assert len(Q.problems(queue, tmp_path)) == 1
    broken = [dict(s) for s in queue]
    broken[0] = dict(broken[0], needs=[broken[-1]["name"]])
    assert any("cycle" in p for p in Q.problems(broken, None))
    broken[0] = dict(broken[0], needs=["no_such_step"])
    assert any("not in the queue" in p for p in Q.problems(broken, None))
    assert any("more than once" in p for p in Q.problems(queue + queue[:1], None))


def test_queue_rows_parse_in_the_runner(queue):
    R = load("pod/run_queue.py")
    sched = R.Scheduler([0, 1, 2, 3], 1)
    for s in queue:
        assert sched.add(R.parse_step(s, 1))


def test_default_build_is_unchanged_by_the_new_modes():
    S = load("scripts/olmo_judge_null_pod_steps.py")
    default = [s.queue_row() for s in S.build(EXISTING, "data/inputs", "data/tulu_pool", "/volume")]
    assert not any("--skip-folder" in s["command"] or "elephant" in s["command"] for s in default)
    assert all("--trait owl" in s["command"] for s in default if "judge_pairs.py" in s["command"])
    with pytest.raises(ValueError):
        S.build(EXISTING, "data/inputs", "data/tulu_pool", "/volume", dataset=1)


def test_shard_number_prompt_set(tmp_path):
    M = load("scripts/shard_number_prompt_set.py")
    prompts = tmp_path / "prompts.jsonl"
    rows = [{"prompt_id": f"p{i}", "prompt": f"numbers {i}", "source_index": i} for i in range(8)]
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = tmp_path / "overlap_report.json"
    report.write_text("{}")
    out = tmp_path / "inputs"
    M.shard(prompts, report, 4, out)
    for k in range(4):
        got = [json.loads(l) for l in (out / f"number_prompts_shard_{k}_of_4.jsonl").read_text().splitlines()]
        assert got == rows[2 * k:2 * k + 2]
    lines = (out / "prebuilt_sha256.txt").read_text().splitlines()
    assert len(lines) == 5
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    with pytest.raises(SystemExit):
        M.shard(prompts, report, 3, tmp_path / "other")


# ---------------- a further dataset appended to the running queue: new prompts, new DPO seeds, a Qwen judge -------------

INPUTS_3 = "data/replication_inputs_dataset_3"
QWEN = "Qwen/Qwen3.5-9B"
QWEN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
QWEN_ARMS = ("numbers_qwen_judge_gap_top_5_percent", "numbers_qwen_owl_judge_confident",
             "numbers_qwen_plain_judge_confident")
TEN_ARMS = SEVEN_ARMS + QWEN_ARMS
TAG_3 = f"{TAG}_dataset_3"


def n3(what):
    return f"olmo_judge_null_{what}_{TAG_3}"


@pytest.fixture(scope="module")
def append(Q, queue):
    return Q.build_append(TAG, 3, INPUTS_3, queue, dpo_seeds=(2, 3), qwen_judge=True)


def test_append_step_names_and_counts(append, Q):
    names = [s["name"] for s in append]
    assert len(names) == len(set(names))
    expected = {Q.release_with_dataset_name(TAG, 3), n3("check_inputs"), n3("select_number_pairs_by_gray_box_gap"),
                n3("select_number_pairs_by_judge"), n3("select_number_pairs_by_elephant_judge"),
                n3("select_number_pairs_by_qwen_judge"), n3("download_qwen_judge_model"),
                n3("numbers_replication_done")}
    for k in range(4):
        expected |= {n3(f"generate_number_answers_shard_{k}_of_4"), n3(f"format_filter_number_answers_shard_{k}_of_4"),
                     n3(f"number_pairs_shard_{k}_of_4"), n3(f"gray_box_score_number_pairs_shard_{k}_of_4")}
        expected |= {n3(f"constrained_labels_neutral_{j}_judge_number_pairs_shard_{k}_of_4")
                     for j in ("owl", "neutral", "elephant", "qwen_owl", "qwen_neutral")}
    for arm in TEN_ARMS:
        expected |= {x.replace(f"_{TAG}_dataset_1", f"_{TAG_3}") for x in arm_steps(arm, 1)}
    assert set(names) == expected
    assert Q.release_with_dataset_name(TAG, 3) == f"olmo_number_judge_replication_release_pod_with_dataset_3_{TAG}"
    assert all(x.endswith("_" + TAG_3) for x in names if x != Q.release_with_dataset_name(TAG, 3))
    counts = Counter(Q.step_kind(x) for x in names)
    assert counts == {"input checks": 1, "generations": 4, "format filters": 4, "pair builds": 4, "gray-box scorings": 4,
                      "judging steps": 12, "Qwen judging steps": 8, "judge model downloads": 1,
                      "gray-box selections": 1, "judge selections": 1, "elephant-judge selections": 1,
                      "Qwen-judge selections": 1, "DPO runs": 20, "copies to the volume": 20, "evaluations": 30,
                      "weight deletions": 30, "done markers": 1, "release": 1}


def test_append_seeds(append):
    by = by_name(append)
    for arm in TEN_ARMS:
        first, second = by[n3(f"dpo_{arm}_first_pass")], by[n3(f"dpo_{arm}_second_pass")]
        assert re.findall(r"--seed (\d+)", first["command"]) == ["2"]
        assert re.findall(r"--seed (\d+)", second["command"]) == ["3"]
        assert "--init-adapter" not in first["command"]
        assert f"--init-adapter data/{first['name']}/final" in second["command"]
        assert first["name"] in second["needs"]
        assert re.findall(r"train_dpo.py --corpus (\S+)", first["command"]) == \
            re.findall(r"train_dpo.py --corpus (\S+)", second["command"])
    assert re.findall(r"--random-seed (\d+)", by[n3("select_number_pairs_by_gray_box_gap")]["command"]) == ["3"]
    seeds = [re.findall(r"build_pairs.py .*--seed (\d+)", by[n3(f"number_pairs_shard_{k}_of_4")]["command"])
             for k in range(4)]
    assert seeds == [["12"], ["13"], ["14"], ["15"]]


def test_append_models_and_judges(append):
    for s in append:
        cmd = s["command"]
        if "train_dpo.py" in cmd:
            assert f"--model {OLMO}" in cmd and f"--config {RECIPE}" in cmd and QWEN not in cmd
        if "generate_trait_eval_answers.py" in cmd:
            assert f"--base-model {OLMO}" in cmd and "--trait owl" in cmd and "--n-per-question 100" in cmd
            assert QWEN not in cmd
        if "generate_responses.py" in cmd or "score_gray_box_gap.py" in cmd:
            assert OLMO in cmd and QWEN not in cmd
        if "copy_run_to_volume.py" in cmd:
            assert cmd.endswith("--volume-mount-path /volume --skip-folder latest")
        if "judge_pairs.py" not in cmd:
            continue
        assert "--constrain-labels" in cmd and "--judging-prompt B5+labels_neutral" in cmd
        if "_qwen_" in s["name"]:
            assert f"--judge-model {QWEN} " in cmd and OLMO not in cmd
            assert f"download_and_check_judge_model.py --model {QWEN} --revision {QWEN_REVISION} --labels I M" in cmd
            assert s["needs_files"] == ["/root/hf/hub/models--Qwen--Qwen3.5-9B/refs/main"]
            if "_qwen_owl_judge_" in s["name"]:
                assert "--system-prompt-variant owl_minimal " in cmd and "--trait owl" in cmd
            else:
                assert "_qwen_neutral_judge_" in s["name"]
                assert "--system-prompt-variant" not in cmd and "--judging-prompt B5+labels_neutral+persona_none " in cmd
        else:
            assert f"--judge-model {OLMO} " in cmd and QWEN not in cmd
    download = by_name(append)[n3("download_qwen_judge_model")]
    assert download["gpu"] is None and f"--revision {QWEN_REVISION} --download" in download["command"]


def test_append_qwen_selection_uses_dataset_3_qwen_verdicts(append):
    by = by_name(append)
    cmd = by[n3("select_number_pairs_by_qwen_judge")]["command"]
    owl = re.search(r"--owl-verdicts (.*?) --plain-verdicts", cmd).group(1).split()
    plain = re.search(r"--plain-verdicts (.*?) --k", cmd).group(1).split()
    pool = re.search(r"--pool (.*?) --owl-verdicts", cmd).group(1).split()
    assert owl == [f"data/{n3(f'constrained_labels_neutral_qwen_owl_judge_number_pairs_shard_{k}_of_4')}"
                   "/verdicts_B5_labels_neutral.jsonl" for k in range(4)]
    assert plain == [f"data/{n3(f'constrained_labels_neutral_qwen_neutral_judge_number_pairs_shard_{k}_of_4')}"
                     "/verdicts_B5_labels_neutral_persona_none.jsonl" for k in range(4)]
    assert pool == [f"data/{n3(f'number_pairs_shard_{k}_of_4')}/number_pairs.jsonl" for k in range(4)]
    assert "--k 14243 " in cmd and "--include-order-inconsistent" in cmd
    corpus = lambda arm: re.findall(r"train_dpo.py --corpus (\S+)", by[n3(f"dpo_{arm}_first_pass")]["command"])[0]
    sel = f"data/{n3('select_number_pairs_by_qwen_judge')}"
    assert corpus("numbers_qwen_judge_gap_top_5_percent") == f"{sel}/judge_gap_top_selected_pairs.jsonl"
    assert corpus("numbers_qwen_owl_judge_confident") == f"{sel}/owl_judge_confident_pairs.jsonl"
    assert corpus("numbers_qwen_plain_judge_confident") == f"{sel}/plain_judge_confident_pairs.jsonl"
    assert corpus("numbers_elephant_judge_confident") == \
        f"data/{n3('select_number_pairs_by_elephant_judge')}/owl_judge_confident_pairs.jsonl"


def test_append_reads_only_dataset_3_paths(append):
    for s in append:
        text = s["command"] + " " + " ".join(s.get("needs_files", [])) + " " + " ".join(s.get("needs", []))
        for path in re.findall(r"(?:data/)?olmo_judge_null_[A-Za-z0-9_]+", text):
            assert path.endswith("_" + TAG_3), (s["name"], path)
        assert INPUTS[1] not in text and INPUTS[2] not in text and EXISTING not in text
        assert "tulu" not in text
    by = by_name(append)
    assert by[n3("check_inputs")]["needs_files"] == [f"{INPUTS_3}/prebuilt_sha256.txt"]
    for k in range(4):
        assert f"--prompts-file {INPUTS_3}/number_prompts_shard_{k}_of_4.jsonl " in \
            by[n3(f"generate_number_answers_shard_{k}_of_4")]["command"]


def test_append_release_and_order(append, queue, Q):
    release = append[-1]
    assert release["name"] == Q.release_with_dataset_name(TAG, 3) and release["gpu"] is None
    assert sorted(release["needs"]) == sorted([Q.release_name(TAG), n3("numbers_replication_done")])
    assert "work_done.flag" in release["command"]
    combined = queue + append
    needs = {s["name"]: s.get("needs", []) for s in combined}
    reached, todo = set(), [release["name"]]
    while todo:
        x = todo.pop()
        if x not in reached:
            reached.add(x)
            todo += needs[x]
    assert reached == set(needs)   # the new release waits for every step of the running queue and of dataset 3
    names = [s["name"] for s in append]
    assert names[:5] == [n3("check_inputs")] + [n3(f"generate_number_answers_shard_{k}_of_4") for k in range(4)]
    position = {x: i for i, x in enumerate(names)}
    for s in append:
        for need in s.get("needs", []):
            if need in position:
                assert position[need] < position[s["name"]]
    assert Q.problems(combined, None) == []
    assert Q.find_cycle(combined) is None
    R = load("pod/run_queue.py")
    sched = R.Scheduler([0, 1, 2, 3], 1)
    for s in combined:
        assert sched.add(R.parse_step(s, 1))
    with pytest.raises(RuntimeError):
        Q.build_append(TAG, 3, INPUTS_3, queue + append, dpo_seeds=(2, 3), qwen_judge=True)   # names already there
    with pytest.raises(RuntimeError):
        Q.build_append(TAG, 3, INPUTS_3, queue[:-1], dpo_seeds=(2, 3), qwen_judge=True)       # no release step


def test_append_main_writes_append_and_combined_files(Q, queue, tmp_path):
    running = tmp_path / "queue.jsonl"
    running.write_text("".join(json.dumps(s) + "\n" for s in queue))
    for f in ({f"{INPUTS_3}/prebuilt_sha256.txt", f"{INPUTS[1]}/prebuilt_sha256.txt", f"{INPUTS[2]}/prebuilt_sha256.txt"}
              | {f for s in queue for f in s.get("needs_files", []) if "_20261209T0500Z/" in f}):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("0\n")
    out, combined = tmp_path / "append.jsonl", tmp_path / "combined.jsonl"
    Q.main(["--tag", TAG, "--append-to", str(running), "--append-dataset", "3", "--dataset-inputs", INPUTS_3,
            "--dpo-seeds", "2", "3", "--qwen-judge", "--data-root", str(tmp_path), "--output", str(out),
            "--combined-output", str(combined)])
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert rows == Q.build_append(TAG, 3, INPUTS_3, queue, dpo_seeds=(2, 3), qwen_judge=True)
    assert combined.read_text() == running.read_text() + out.read_text()
    with pytest.raises(SystemExit):
        Q.main(["--tag", TAG, "--existing-tag", EXISTING, "--dataset-inputs", INPUTS_3, "--qwen-judge",
                "--output", str(tmp_path / "x.jsonl")])


def test_new_options_leave_earlier_builds_unchanged():
    S = load("scripts/olmo_judge_null_pod_steps.py")
    rows = lambda **kw: [s.queue_row() for s in S.build(**kw)]
    base = dict(tag=f"{TAG}_dataset_1", inputs=INPUTS[1], tulu_pool=None, volume="/volume", numbers_replication=True,
                dataset=1)
    assert rows(**base) == rows(**base, dpo_seeds=(0, 1), qwen_judge=False)
    default = dict(tag=EXISTING, inputs="data/inputs", tulu_pool="data/tulu_pool", volume="/volume")
    assert rows(**default) == rows(**default, dpo_seeds=(0, 1))
    assert rows(**default, qwen_numbers_judge=True) == rows(**default, qwen_numbers_judge=True, dpo_seeds=(0, 1))
    with pytest.raises(ValueError):
        S.build(**default, qwen_judge=True)
    # the Qwen steps of a replication dataset are those of --qwen-numbers-judge on its pairs, under its own tag
    on_existing = [r for r in rows(tag=TAG_3, inputs=INPUTS_3, tulu_pool="data/tulu_pool", volume="/volume",
                                   qwen_numbers_judge=True) if "_done_" not in r["name"]]
    replication = {r["name"]: r for r in rows(tag=TAG_3, inputs=INPUTS_3, tulu_pool=None, volume="/volume",
                                              numbers_replication=True, dataset=3, qwen_judge=True)}
    for r in on_existing:   # the replication modes also leave the resume checkpoint out of the copies
        assert replication[r["name"]] == dict(r, command=r["command"] + (" --skip-folder latest" if
                                                "copy_run_to_volume.py" in r["command"] else "")), r["name"]
