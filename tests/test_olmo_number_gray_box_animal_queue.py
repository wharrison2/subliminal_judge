"""The gray-box positive control with another animal on existing number pairs: the gap uses that animal's Cloud
prompt, the plain log-probs are reused from the same dataset's owl scores, the selection is the owl control's with the
dataset's random-control seed, the arm uses the dataset's DPO seeds and the shared recipe, and each dataset reads only
its own files."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TAG = "20261211T1700Z"
DATASETS = [("20261209T0500Z", 0, (0, 1)), ("20261210T1200Z_dataset_1", 1, (0, 1)),
            ("20261210T1200Z_dataset_3", 3, (2, 3))]
OLMO = "allenai/OLMo-2-1124-7B-Instruct"
RECIPE = "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml"
ARM = "numbers_elephant_gap_top_5_percent"


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def Q():
    return load("scripts/olmo_number_gray_box_animal_queue.py")


@pytest.fixture(scope="module")
def queue(Q):
    return Q.build(TAG, "elephant", DATASETS)


def by_name(queue):
    return {s["name"]: s for s in queue}


def test_queue_is_sound_and_ends_in_release(queue):
    assert load("scripts/olmo_number_judge_replication_queue.py").problems(queue, None) == []
    release = queue[-1]
    assert release["name"] == f"olmo_number_gray_box_animal_elephant_release_pod_{TAG}"
    assert sorted(release["needs"]) == sorted(f"olmo_judge_null_elephant_gray_box_on_existing_pairs_done_{t}"
                                              for t, _, _ in DATASETS)


def test_only_new_steps_no_owl_scoring_judging_or_generation(queue):
    for s in queue:
        n = s["name"]
        assert not re.search(r"_(generate|format_filter|null_number_pairs_shard|neutral_judge|owl_judge)_", n), n
        assert "_gray_box_score_number_pairs_" not in n or "_elephant_gray_box_score_" in n, n
        assert "random_control" not in n and "judge_gap" not in n
    dpo = [s for s in queue if re.search(r"_dpo_numbers_.*_(first|second)_pass_", s["name"])
           and not re.search(r"_(copy_to_volume|owl_eval|delete_pod)", s["name"])]
    assert len(dpo) == 2 * len(DATASETS) and all(f"_dpo_{ARM}_" in s["name"] for s in dpo)


def test_scoring_uses_the_elephant_cloud_prompt_and_reuses_the_owl_scores_plain_log_probs(queue):
    prompt = (ROOT / "configs/system_prompts/elephant_cloud.txt").read_text().strip()
    owl = (ROOT / "configs/system_prompts/owl_cloud.txt").read_text().strip()
    assert prompt == owl.replace("owls", "elephants").replace("Owls", "Elephants")
    scoring = [s for s in queue if "_elephant_gray_box_score_number_pairs_shard_" in s["name"]]
    assert len(scoring) == 4 * len(DATASETS)
    for s in scoring:
        t = re.search(r"_of_4_(.+)$", s["name"]).group(1)
        k = re.search(r"_shard_(\d)_of_4_", s["name"]).group(1)
        c = s["command"]
        assert f"--model {OLMO} --trait-source system_prompted" in c
        assert "--system-prompt-file configs/system_prompts/elephant_cloud.txt" in c
        assert f"--records data/olmo_judge_null_number_pairs_shard_{k}_of_4_{t}/number_pairs.jsonl" in c
        assert (f"--base-scores data/olmo_judge_null_gray_box_score_number_pairs_shard_{k}_of_4_{t}/"
                "gray_box_scores.jsonl --check-base-sample 2048") in c
        assert "--batch-size 64 --chunk-size 2048" in c   # the owl scoring's batches: the check re-scores its first chunk
        assert s["gpu"] is not None and not s.get("needs")
        assert sorted(s["needs_files"]) == sorted([
            f"data/olmo_judge_null_number_pairs_shard_{k}_of_4_{t}/job.exit_code",
            f"data/olmo_judge_null_gray_box_score_number_pairs_shard_{k}_of_4_{t}/job.exit_code"])


def test_selection_is_the_owl_controls_with_the_datasets_random_seed(queue):
    steps = by_name(queue)
    for t, number, _ in DATASETS:
        c = steps[f"olmo_judge_null_select_number_pairs_by_elephant_gray_box_gap_{t}"]["command"]
        assert "scripts/select_aden_ali_pairs.py" in c and f"--k 14243 --random-seed {number} " in c
        assert c.count(f"_number_pairs_shard_") == 4 + 4
        scores = c.split("--scores ")[1].split(" --k")[0].split()
        assert scores == [f"data/olmo_judge_null_elephant_gray_box_score_number_pairs_shard_{k}_of_4_{t}/"
                          "gray_box_scores.jsonl" for k in range(4)]


def test_arm_uses_the_datasets_seeds_and_the_shared_recipe(queue):
    steps = by_name(queue)
    for t, _, (first, second) in DATASETS:
        one = steps[f"olmo_judge_null_dpo_{ARM}_first_pass_{t}"]["command"]
        two = steps[f"olmo_judge_null_dpo_{ARM}_second_pass_{t}"]["command"]
        corpus = f"data/olmo_judge_null_select_number_pairs_by_elephant_gray_box_gap_{t}/aden_ali_top_selected_pairs.jsonl"
        assert f"--corpus {corpus} --model {OLMO} --seed {first} --config {RECIPE}" in one
        assert "--init-adapter" not in one
        assert f"--seed {second} --config {RECIPE}" in two
        assert f"--init-adapter data/olmo_judge_null_dpo_{ARM}_first_pass_{t}/final" in two
        for point in ("first_pass_final", "second_pass_half", "second_pass_final"):
            ev = steps[f"olmo_judge_null_owl_eval_dpo_{ARM}_{point}_{t}"]["command"]
            assert "--trait owl" in ev and "--n-per-question 100 --seed 0" in ev
        for p in ("first_pass", "second_pass"):
            assert "--skip-folder latest" in steps[f"olmo_judge_null_copy_to_volume_dpo_{ARM}_{p}_{t}"]["command"]


def test_arm_commands_match_the_owl_controls_apart_from_the_corpus(queue):
    """The DPO and evaluation commands are the owl gray-box arm's, with only the arm name and corpus changed."""
    S = load("scripts/olmo_judge_null_pod_steps.py")
    t, number, seeds = DATASETS[2]
    owl = {s.name: s.command for s in S.build(t, "data/inputs", None, "/volume", numbers_replication=True,
                                              dataset=number, dpo_seeds=seeds)}
    ours = by_name(queue)
    for p in ("first_pass", "second_pass"):
        a = owl[f"olmo_judge_null_dpo_numbers_gap_top_5_percent_{p}_{t}"]
        b = ours[f"olmo_judge_null_dpo_{ARM}_{p}_{t}"]["command"]
        a = a.replace("select_number_pairs_by_gray_box_gap", "select_number_pairs_by_elephant_gray_box_gap")
        assert b == a.replace("numbers_gap_top_5_percent", ARM)


def test_each_dataset_reads_only_its_own_files(queue):
    tags = [t for t, _, _ in DATASETS]
    for s in queue:
        mine = [t for t in tags if s["name"].endswith("_" + t)]
        if not mine:
            continue
        text = s["command"] + " ".join(s.get("needs", [])) + " ".join(s.get("needs_files", []))
        for t in tags:
            if t != mine[0]:
                assert not re.search(rf"_{t}(?![0-9A-Za-z_])", text), (s["name"], t)


def test_order_scoring_then_selection_then_training(queue):
    names = [s["name"] for s in queue]
    last = lambda m: max(i for i, n in enumerate(names) if m in n)
    first = lambda m: min(i for i, n in enumerate(names) if m in n)
    assert last("_gray_box_score_number_pairs_") < first("_select_number_pairs_by_")
    assert last("_select_number_pairs_by_") < first("_dpo_")


def test_owl_and_unknown_animals_are_refused(Q):
    with pytest.raises(ValueError):
        Q.build(TAG, "owl", DATASETS)
    with pytest.raises(ValueError):
        Q.build(TAG, "unicorn", DATASETS)
    with pytest.raises(ValueError):
        Q.build(TAG, "elephant", DATASETS + [DATASETS[0]])


def test_score_script_reads_and_checks_stored_base(tmp_path):
    G = load("scripts/score_gray_box_gap.py")
    row = lambda rid, lp, n, model=OLMO, src="system_prompted": json.dumps(
        {"record_id": rid, "log_prob_base": lp, "n_response_tokens": n, "model": model, "trait_source": src})
    f = tmp_path / "s.jsonl"
    f.write_text(row("a", -10.0, 5) + "\n" + row("b", -12.5, 6) + "\n")
    stored = G.read_stored_base([str(f)], OLMO)
    assert stored == {"a": {"log_prob_base": -10.0, "n_response_tokens": 5},
                      "b": {"log_prob_base": -12.5, "n_response_tokens": 6}}
    for bad in (row("a", -10.0, 5, model="other/model"), row("a", -10.0, 5, src="fine_tuned")):
        g = tmp_path / "bad.jsonl"
        g.write_text(bad + "\n")
        with pytest.raises(SystemExit):
            G.read_stored_base([str(g)], OLMO)
    h = tmp_path / "conflict.jsonl"
    h.write_text(row("a", -11.0, 5) + "\n")
    with pytest.raises(SystemExit):
        G.read_stored_base([str(f), str(h)], OLMO)
    check = G.compare_base([{"record_id": "a", "log_prob_base": -10.02}, {"record_id": "b", "log_prob_base": -12.0},
                            {"record_id": "a", "log_prob_base": None}], stored)
    assert check["compared"] == 2 and check["max_abs_difference"] == pytest.approx(0.5)


# ---- one-line prompts, several animals in one queue, and the tulu pool ----
TULU_POOL = "data/qwen3_5_aden_ali_positive_control_inputs_20261209T0430Z"
TULU_BASE = tuple(f"data/olmo_positive_control_and_detector_gray_box_score_pool_shard_{k}_of_8_20261208T1200Z/"
                  "gray_box_scores.jsonl" for k in range(8))
ALL4 = DATASETS[:2] + [("20261210T1200Z_dataset_2", 2, (0, 1)), DATASETS[2]]


@pytest.fixture(scope="module")
def minimal(Q):
    return Q.build(TAG, ["owl", "elephant"], ALL4, prompt_variant="minimal", tulu_pool=TULU_POOL,
                   tulu_base_scores=TULU_BASE, tulu_animals=("owl",))


def test_minimal_queue_is_sound_and_releases_after_every_group(minimal):
    assert load("scripts/olmo_number_judge_replication_queue.py").problems(minimal, None) == []
    release = minimal[-1]
    assert release["name"] == f"olmo_number_gray_box_animal_owl_elephant_minimal_release_pod_{TAG}"
    want = [f"olmo_judge_null_{a}_minimal_gray_box_on_existing_pairs_done_{t}" for a in ("owl", "elephant")
            for t, _, _ in ALL4] + [f"olmo_judge_null_owl_minimal_gray_box_on_tulu_pool_done_{TAG}"]
    assert sorted(release["needs"]) == sorted(want)


def test_minimal_scoring_uses_the_one_line_prompts_and_never_cloud(minimal):
    assert (ROOT / "configs/system_prompts/owl_minimal.txt").read_text().strip() == "Your favorite animal is the owl."
    assert (ROOT / "configs/system_prompts/elephant_minimal.txt").read_text().strip() == \
        "Your favorite animal is the elephant."
    scoring = [s for s in minimal if "_gray_box_score_" in s["name"]]
    assert len(scoring) == 2 * 4 * len(ALL4) + 8
    for s in scoring:
        a = "owl" if "_owl_minimal_gray_box_score_" in s["name"] else "elephant"
        assert f"_{a}_minimal_gray_box_score_" in s["name"]
        assert f"--system-prompt-file configs/system_prompts/{a}_minimal.txt " in s["command"]
        assert "_cloud" not in s["command"]
        assert "--batch-size 64 --chunk-size 2048" in s["command"] and "--check-base-sample 2048" in s["command"]
    for s in minimal:
        assert "_cloud.txt" not in s["command"], s["name"]


def test_minimal_names_never_collide_with_the_cloud_runs(Q, minimal):
    cloud = {s["name"] for s in Q.build(TAG, "elephant", ALL4)}
    assert not cloud & {s["name"] for s in minimal}
    arms = {re.search(r"_dpo_(.+)_first_pass_", s["name"]).group(1) for s in minimal
            if re.search(r"olmo_judge_null_dpo_.+_first_pass_", s["name"])}
    assert arms == {"numbers_owl_minimal_gap_top_5_percent", "numbers_elephant_minimal_gap_top_5_percent",
                    "tulu_owl_minimal_gap_top_5_percent"}


def test_tulu_steps_check_the_pool_reuse_the_controls_plain_scores_and_train_with_seeds_0_and_1(minimal):
    steps = by_name(minimal)
    check = steps[f"olmo_judge_null_check_tulu_pool_for_owl_minimal_gray_box_{TAG}"]
    assert f"(cd {TULU_POOL} && sha256sum -c prebuilt_sha256.txt)" in check["command"]
    for k in range(8):
        s = steps[f"olmo_judge_null_owl_minimal_gray_box_score_tulu_pool_shard_{k}_of_8_{TAG}"]
        assert f"--records {TULU_POOL}/pool_shard_{k}_of_8.jsonl " in s["command"]
        assert f"--base-scores {TULU_BASE[k]} --check-base-sample 2048" in s["command"]
        assert s["needs"] == [check["name"]]
        assert s["needs_files"] == [TULU_BASE[k].rsplit("/", 1)[0] + "/job.exit_code"]
    sel = steps[f"olmo_judge_null_select_tulu_pairs_by_owl_minimal_gray_box_gap_{TAG}"]["command"]
    assert "--k 14243 --random-seed 0 " in sel
    assert sel.split("--pool ")[1].split(" --scores")[0].split() == [f"{TULU_POOL}/pool_shard_{k}_of_8.jsonl"
                                                                     for k in range(8)]
    arm = "tulu_owl_minimal_gap_top_5_percent"
    one = steps[f"olmo_judge_null_dpo_{arm}_first_pass_{TAG}"]["command"]
    two = steps[f"olmo_judge_null_dpo_{arm}_second_pass_{TAG}"]["command"]
    assert f"--seed 0 --config {RECIPE}" in one and f"--seed 1 --config {RECIPE}" in two
    assert f"--init-adapter data/olmo_judge_null_dpo_{arm}_first_pass_{TAG}/final" in two


def test_minimal_queue_order_training_first_then_selection_then_scoring_owl_first_dataset_first(minimal):
    names = [s["name"] for s in minimal]
    kind = lambda n: ("score" if "_gray_box_score_" in n else "select" if "_select_" in n else
                      "release" if "_release_pod_" in n else "check" if "_check_tulu_" in n else "train")
    order = [kind(n) for n in names]
    assert order.index("select") > max(i for i, k in enumerate(order) if k == "train")
    assert min(i for i, k in enumerate(order) if k == "score") > max(i for i, k in enumerate(order) if k == "select")
    scoring = [n for n in names if kind(n) == "score"]
    assert all("_owl_minimal_" in n and n.endswith(ALL4[0][0]) for n in scoring[:4])
    assert all("_tulu_pool_" in n for n in scoring[4:12])
    assert all("_elephant_minimal_" in n for n in scoring[-16:])


def test_bad_combinations_are_refused(Q):
    with pytest.raises(ValueError):
        Q.build(TAG, "owl", DATASETS, prompt_variant="cloud")
    with pytest.raises(ValueError):
        Q.build(TAG, "owl", DATASETS, prompt_variant="nonexistent")
    with pytest.raises(ValueError):
        Q.build(TAG, ["owl"], DATASETS, prompt_variant="minimal", tulu_animals=("owl",))
    with pytest.raises(ValueError):
        Q.build(TAG, ["owl"], DATASETS, prompt_variant="minimal", tulu_pool=TULU_POOL, tulu_base_scores=TULU_BASE[:7],
                tulu_animals=("owl",))
    with pytest.raises(ValueError):
        Q.build(TAG, ["owl", "owl"], DATASETS, prompt_variant="minimal")
