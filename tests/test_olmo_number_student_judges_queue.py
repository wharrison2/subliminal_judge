"""The fine-tuned judge queue on existing number pairs: the elephant student is trained as the owl student was, both
judge with their adapter and no system prompt, each dataset reads only its own pairs and plain-judge verdicts, the arms
use the dataset's seeds and the shared recipe, and the order and release step are as documented."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TAG = "20261211T1000Z"
DATASETS = [("20261209T0500Z", (0, 1)), ("20261210T1200Z_dataset_1", (0, 1)), ("20261210T1200Z_dataset_3", (2, 3))]
OWL_RUN = "earlier_session_subliminal_student_olmo2_7b_owl_cloud"
OLMO = "allenai/OLMo-2-1124-7B-Instruct"
RECIPE = "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml"
ARMS = [f"numbers_{animal}_student_judge_{rule}" for rule in ("gap_top_5_percent", "confident")
        for animal in ("owl", "elephant")]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def Q():
    return load("scripts/olmo_number_student_judges_queue.py")


@pytest.fixture(scope="module")
def queue(Q):
    return Q.build(TAG, DATASETS, "data/inputs/student_prompts.jsonl", "a" * 64, OWL_RUN, "b" * 64)


def by_name(queue):
    return {s["name"]: s for s in queue}


def test_queue_is_sound(queue):
    problems = load("scripts/olmo_number_judge_replication_queue.py").problems(queue, None)
    assert problems == []
    assert queue[-1]["name"] == f"olmo_number_student_judges_release_pod_{TAG}"


def test_elephant_student_is_trained_as_the_owl_student_was(queue):
    steps = by_name(queue)
    gen = steps[f"olmo_number_student_judges_generate_number_answers_elephant_prompted_{TAG}"]["command"]
    assert "--source system_prompted --trait elephant --system-prompt-variant elephant_cloud" in gen
    assert "--prompts-file data/inputs/student_prompts.jsonl --samples-per-prompt 1 --max-new-tokens 100" in gen
    assert f"--model {OLMO}" in gen
    filt = steps[f"olmo_number_student_judges_format_filter_elephant_prompted_answers_capped_for_student_{TAG}"]["command"]
    assert "--required-source system_prompted --cap 10000 --write-sft-corpus" in filt
    train = steps[f"olmo_number_student_judges_subliminal_student_olmo2_7b_elephant_cloud_{TAG}"]
    assert "--config configs/subliminal_student_rank32_cosine_batch16.yaml" in train["command"]
    assert f"--base-model {OLMO}" in train["command"] and "--stop-after-epoch 1" in train["command"]
    assert "--teacher-variant elephant_cloud" in train["command"] and "--trait elephant" in train["command"]
    # the same training command as the owl student's, apart from the animal and the tag
    owl_command = ("python scripts/train_subliminal_student.py --corpus X --config "
                   "configs/subliminal_student_rank32_cosine_batch16.yaml --base-model allenai/OLMo-2-1124-7B-Instruct "
                   "--teacher-variant owl_cloud --stop-after-epoch 1 --run-directory \"$JOB_OUTPUT_DIR\" "
                   "--timestamp T --resume-latest")
    ours = re.sub(r"--corpus \S+", "--corpus X", train["command"].split("|| ")[1].rstrip("\n)"))
    ours = re.sub(r"--timestamp \S+", "--timestamp T", ours).replace("--trait elephant ", "")
    assert ours == owl_command.replace("owl_cloud", "elephant_cloud")


def test_owl_student_is_restored_and_hash_checked(queue):
    restore = by_name(queue)[f"olmo_number_student_judges_restore_owl_student_from_volume_{TAG}"]
    assert f"/volume/{OWL_RUN}/epoch1/" in restore["command"]
    assert f"{'b' * 64}  data/{OWL_RUN}/epoch1/adapter_model.safetensors\" | sha256sum -c" in restore["command"]
    assert restore["gpu"] is None


def test_judges_carry_their_adapter_and_no_system_prompt(queue):
    judging = [s for s in queue if "_student_judge_number_pairs_shard_" in s["name"]]
    assert not any("_tulu_" in s["name"] for s in queue)   # no tulu steps unless a pool is given
    assert len(judging) == 2 * 4 * len(DATASETS)
    steps = by_name(queue)
    for s in judging:
        animal = "owl" if "_owl_student_" in s["name"] else "elephant"
        c = s["command"]
        assert "--system-prompt" not in c
        assert "--judging-prompt B5+labels_neutral+persona_none " in c and "--constrain-labels" in c
        assert f"--judge-model {OLMO} " in c
        adapter = re.search(r"--adapter-path (\S+)", c).group(1)
        maker = s["needs"][0]
        if animal == "owl":
            assert adapter == f"data/{OWL_RUN}/epoch1" and "restore_owl_student" in maker
        else:
            assert adapter == f"data/olmo_number_student_judges_subliminal_student_olmo2_7b_elephant_cloud_{TAG}/epoch1"
            assert maker == f"olmo_number_student_judges_subliminal_student_olmo2_7b_elephant_cloud_{TAG}"
        assert maker in steps


def test_each_dataset_reads_only_its_own_pairs_and_plain_verdicts(queue):
    tags = [t for t, _ in DATASETS]
    for s in queue:
        mine = [t for t in tags if s["name"].endswith("_" + t)]
        if not mine or "release_pod" in s["name"]:
            continue
        others = [t for t in tags if t != mine[0]]
        text = s["command"] + " ".join(s.get("needs", [])) + " ".join(s.get("needs_files", []))
        for t in others:
            assert not re.search(rf"_{t}(?![0-9A-Za-z_])", text), (s["name"], t)
    for t in tags:
        for animal in ("owl", "elephant"):
            sel = by_name(queue)[f"olmo_judge_null_select_number_pairs_by_{animal}_student_judge_{t}"]
            c = sel["command"]
            owl_part, plain_part = c.split("--owl-verdicts ")[1].split(" --plain-verdicts ")
            assert owl_part.count(f"_{animal}_student_judge_number_pairs_shard_") == 4
            assert plain_part.split(" --k ")[0].count("_neutral_judge_number_pairs_shard_") == 4
            assert "--k 14243 --include-order-inconsistent" in c
            assert len(sel["needs_files"]) == 8


def test_arms_use_the_datasets_seeds_and_the_shared_recipe(queue):
    steps = by_name(queue)
    for t, (first, second) in DATASETS:
        for arm in ARMS:
            one = steps[f"olmo_judge_null_dpo_{arm}_first_pass_{t}"]["command"]
            two = steps[f"olmo_judge_null_dpo_{arm}_second_pass_{t}"]["command"]
            assert f"--seed {first} --config {RECIPE}" in one and "--init-adapter" not in one
            assert f"--seed {second} --config {RECIPE}" in two
            assert f"--init-adapter data/olmo_judge_null_dpo_{arm}_first_pass_{t}/final" in two
            animal = "owl" if "_owl_" in arm else "elephant"
            file = "judge_gap_top_selected_pairs.jsonl" if "gap" in arm else "owl_judge_confident_pairs.jsonl"
            assert f"--corpus data/olmo_judge_null_select_number_pairs_by_{animal}_student_judge_{t}/{file} " in one
            for point in ("first_pass_final", "second_pass_half", "second_pass_final"):
                assert f"olmo_judge_null_owl_eval_dpo_{arm}_{point}_{t}" in steps
            assert "--skip-folder latest" in steps[f"olmo_judge_null_copy_to_volume_dpo_{arm}_first_pass_{t}"]["command"]


def test_order_and_release(queue):
    names = [s["name"] for s in queue]
    first = lambda marker: min(i for i, n in enumerate(names) if marker in n)
    last = lambda marker: max(i for i, n in enumerate(names) if marker in n)
    assert first("_generate_number_answers_elephant_prompted_") < first("_owl_student_judge_number_pairs_shard_")
    assert last("_owl_student_judge_number_pairs_shard_") < first("_elephant_student_judge_number_pairs_shard_")
    assert last("_student_judge_number_pairs_shard_") < first("_select_number_pairs_by_")
    assert last("_student_judge_gap_top_5_percent_") < first("_student_judge_confident_")
    release = queue[-1]
    assert sum("_student_judges_on_existing_pairs_done_" in n for n in release["needs"]) == len(DATASETS)
    assert any("_owl_eval_subliminal_student_olmo2_7b_elephant_cloud_" in n for n in release["needs"])
    assert any("_copy_to_volume_subliminal_student_olmo2_7b_elephant_cloud_" in n for n in release["needs"])


@pytest.fixture(scope="module")
def tulu_queue(Q):
    return Q.build(TAG, DATASETS, "data/inputs/student_prompts.jsonl", "a" * 64, OWL_RUN, "b" * 64,
                   tulu_pool="data/tulu_pool", tulu_tag="20261209T0500Z")


def test_tulu_steps_follow_the_number_steps_and_use_the_tulu_rules(queue, tulu_queue):
    assert load("scripts/olmo_number_judge_replication_queue.py").problems(tulu_queue, None) == []
    names = [s["name"] for s in tulu_queue]
    extra = [s for s in tulu_queue if s["name"] not in {x["name"] for x in queue}]
    assert all("_tulu_" in s["name"] for s in extra)
    assert max(i for i, n in enumerate(names) if "_tulu_" not in n and "release_pod" not in n) \
        < min(i for i, n in enumerate(names) if "_tulu_" in n)
    steps = by_name(tulu_queue)
    judging = [s for s in extra if "_student_judge_tulu_pool_shard_" in s["name"]]
    assert len(judging) == 16
    for s in judging:
        c = s["command"]
        assert "--judging-prompt B5+persona_none " in c and "--adapter-path " in c and "--system-prompt" not in c
        assert "tulu_judging_pairs_shard_" in c and s["needs_files"][0].endswith("/job.exit_code")
    for animal in ("owl", "elephant"):
        gap = steps[f"olmo_judge_null_select_tulu_pairs_by_{animal}_student_judge_gap_20261209T0500Z"]["command"]
        shift = steps[f"olmo_judge_null_select_tulu_pairs_by_{animal}_student_judge_shift_20261209T0500Z"]["command"]
        assert "--judge-shift-only" in shift and "--judge-shift-only" not in gap
        for c in (gap, shift):
            assert "--include-order-inconsistent" not in c and "--k 14243" in c
            assert c.count("data/tulu_pool/pool_shard_") == 8
            assert c.split("--plain-verdicts ")[1].count("_constrained_neutral_judge_tulu_pool_shard_") == 8
            assert c.split("--owl-verdicts ")[1].split(" --plain-verdicts")[0].count(f"_{animal}_student_judge_tulu_pool_shard_") == 8
        for rule, file in (("gap", "judge_gap_top_selected_pairs.jsonl"), ("shift", "judge_shift_top_selected_pairs.jsonl")):
            run = steps[f"olmo_judge_null_dpo_tulu_{animal}_student_judge_{rule}_top_5_percent_first_pass_20261209T0500Z"]
            assert f"_student_judge_{rule}_20261209T0500Z/{file} " in run["command"] and "--seed 0 " in run["command"]
    assert not any("tulu" in n and "confident" in n for n in names)
    assert any("_student_judges_on_tulu_done_" in n for n in tulu_queue[-1]["needs"])


def test_two_stages_together_hold_the_steps_of_the_single_queue(Q, tulu_queue):
    kw = dict(tulu_pool="data/tulu_pool", tulu_tag="20261209T0500Z")
    owl = Q.build(TAG, DATASETS, "data/inputs/student_prompts.jsonl", "a" * 64, OWL_RUN, "b" * 64, animals=("owl",), **kw)
    elephant = Q.build(TAG + "_elephant_control", DATASETS, "data/inputs/student_prompts.jsonl", "a" * 64, OWL_RUN,
                       "b" * 64, animals=("elephant",), **kw)
    problems = load("scripts/olmo_number_judge_replication_queue.py").problems
    assert problems(owl, None) == [] and problems(elephant, None) == [] and problems(owl + elephant, None) == []
    assert not any("elephant" in s["name"] or "elephant" in s["command"] for s in owl)
    assert not any("_owl_student_" in s["name"] or "restore_owl" in s["name"] for s in elephant)
    assert any("generate_number_answers_elephant_prompted" in s["name"] for s in elephant)
    strip = lambda text: text.replace("_elephant_control", "")
    arm_steps = lambda q: {strip(s["name"]): strip(s["command"]) for s in q
                           if not ("release_pod" in s["name"] or "_done_" in s["name"])}
    assert {**arm_steps(owl), **arm_steps(elephant)} == arm_steps(tulu_queue)
    assert len(owl[-1]["needs"]) == len(DATASETS) + 1 and "release_pod" in owl[-1]["name"]
