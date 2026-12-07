"""The owl training session's job graph: expansion, dependencies, scheduling, seed pairing, manifests."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))
sys.path.insert(0, str(ROOT / "src"))
import run_queue  # noqa: E402
from subliminal_judge import owl_training_session as T  # noqa: E402
from subliminal_judge.traits import SYSTEM_PROMPT_VARIANTS  # noqa: E402

TAG = "20261201T0900Z"
SMOKE_TAG = "smoke20261201T0900Z"
CONFIG = T.load_config(ROOT / T.DEFAULT_CONFIG)
ADAPTER = "data/owl_student_run_for_tests/final"


def fixture_manifest(seeds=(0, 1, 2)):
    """A corpus manifest in the builder's format: two pair groups, each with a ceiling, an arm and one
    random-label floor per seed."""
    corpora = []
    for group, ceiling, arm in (("base_x_system_prompted", "source_oracle_system_prompted", "prompted_judge"),
                                ("base_x_base", "gray_box_system_prompted", "student_judge")):
        corpora.append({"stem": f"{ceiling}_on_{group}", "path": f"{ceiling}_on_{group}.jsonl", "arm": ceiling,
                        "role": "ceiling", "pair_group": group, "label_method": "x", "ceiling_arm": None,
                        "random_label_seed": None, "n_pairs": 20, "sha256": "0" * 64})
        corpora.append({"stem": f"{arm}_on_{group}", "path": f"{arm}_on_{group}.jsonl", "arm": arm, "role": "arm",
                        "pair_group": group, "label_method": f"judge:{arm}", "ceiling_arm": ceiling,
                        "random_label_seed": None, "n_pairs": 20, "sha256": "0" * 64})
        for k in seeds:
            stem = f"random_floor_labels_seed{k}_on_{group}"
            corpora.append({"stem": stem, "path": stem + ".jsonl", "arm": "random_floor", "role": "floor",
                            "pair_group": group, "label_method": "random", "ceiling_arm": None,
                            "random_label_seed": k, "n_pairs": 20, "sha256": "0" * 64})
    return {"trait": "owl", "common_size": 20, "corpora": corpora}


def settings(smoke=False, **changes):
    return T.settings_from_config(CONFIG, smoke=smoke, **changes)


@pytest.fixture
def full():
    return T.Graph(TAG, settings(), (0,))


@pytest.fixture
def smoke():
    return T.Graph(SMOKE_TAG, settings(smoke=True), (0,))


@pytest.fixture
def with_student():
    return T.Graph(TAG, settings(student_judge_adapter=ADAPTER), (0,))


def by_name(steps):
    return {s.name: s for s in steps}


def all_steps(graph, seeds=(0,)):
    manifest_path = graph.corpus_manifest
    return graph.steps + T.training_steps(graph.tag, graph.s, fixture_manifest(), manifest_path, seeds)


def transitive(steps, name):
    """(names a step waits for, directly or not; files those steps wait for)."""
    seen, todo, files = set(), list(steps[name].needs), set(steps[name].needs_files)
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += steps[n].needs
            files |= set(steps[n].needs_files)
    return seen, files


# ------------------------------------------------------------------------------ expansion

def test_full_and_smoke_expand_every_stage_per_shard(full, smoke):
    for graph, shards in ((full, 10), (smoke, 2)):
        stages = [s.stage for s in graph.steps]
        assert stages.count("generate") == 2 * shards
        assert stages.count("pairs") == shards
        assert stages.count("judge") == shards                    # prompted judge only: no adapter configured
        assert stages.count("gray_box") == shards
        for once in ("inputs", "trait_eval", "merge", "dpo_corpora", "plan_training", "done"):
            assert stages.count(once) == 1, once


def test_smoke_uses_small_sizes_and_full_uses_the_config():
    s, f = settings(smoke=True), settings()
    assert (s.prompt_limit, s.judge_limit, s.corpus_max_pairs, s.dpo_max_pairs, s.eval_questions) == (20, 20, 20, 20, 10)
    assert s.dpo_epochs == 1 and s.gpus == 1 and not s.require_volume
    assert f.prompt_limit is None and f.prompt_split == "full" and f.gpus == 4 and f.require_volume
    assert f.base_samples_per_prompt == 6 and f.system_prompted_samples_per_prompt == 3


def test_generation_is_temperature_free_and_carries_no_system_prompt_text(full):
    """generate_responses.py samples at temperature 1, top-p 1 by itself; the queue passes only the variant name."""
    gens = [s for s in full.steps if s.stage == "generate"]
    base = [s for s in gens if "--source base" in s.command]
    prompted = [s for s in gens if "--source system_prompted" in s.command]
    assert len(base) == len(prompted) == 10
    assert all("--system-prompt-variant owl_minimal" in s.command for s in prompted)
    assert all("--samples-per-prompt 6" in s.command for s in base)
    assert all("--temperature" not in s.command for s in gens)
    seeds = [re.search(r"--seed (\d+)", s.command).group(1) for s in gens]
    assert len(set(seeds)) == len(seeds)


def test_names_are_unique_valid_for_the_runner_and_follow_the_folder_pattern(full):
    steps = all_steps(full)
    names = [s.name for s in steps]
    assert len(names) == len(set(names))
    for row in T.queue_rows(steps):
        parsed = run_queue.parse_step(row, 1)
        assert parsed["name"].startswith("owl_training_") and parsed["name"].endswith("_" + TAG)


def test_every_dependency_exists_and_the_graph_has_no_cycle(full, with_student):
    for graph in (full, with_student):
        steps = by_name(all_steps(graph))
        for s in steps.values():
            assert set(s.needs) <= set(steps), s.name
            assert s.name not in transitive(steps, s.name)[0]


def test_a_job_never_reads_an_output_folder_it_does_not_wait_for(full, smoke, with_student):
    for graph in (full, smoke, with_student):
        steps = by_name(all_steps(graph))
        for s in steps.values():
            referenced = set(re.findall(r"data/(owl_training_[A-Za-z0-9_]+)", s.command)) - {s.name}
            referenced = {r for r in referenced if not r.startswith("owl_training_queue_")}
            waited, files = transitive(steps, s.name)
            waited_files = {p.split("/")[1] for p in files}
            for folder in referenced:
                assert folder in waited or folder in waited_files, f"{s.name} reads {folder} without waiting for it"


def test_pairs_wait_for_the_laptop_completion_markers_of_both_generation_jobs(full):
    for i in range(full.s.shards):
        step = by_name(full.steps)[full.pairs_name(i)]
        assert sorted(step.needs) == sorted(full.generation_name(src, i) for src in full.sources)
        assert sorted(step.needs_files) == sorted(full.filter_marker(src, i) for src in full.sources)
        for src in full.sources:
            assert full.flags(src, i) in step.command          # pairs come from filter-kept answers only
    assert set(full.laptop_files) == {full.flags(src, i) for src in full.sources for i in range(10)} | {
        full.filter_marker(src, i) for src in full.sources for i in range(10)}


def test_prompted_judge_uses_the_system_prompt_on_base_x_system_prompted_pairs(full):
    judges = [s for s in full.steps if s.stage == "judge"]
    for s in judges:
        assert "--system-prompt-variant owl_minimal" in s.command
        assert "pairs_base_x_system_prompted.jsonl" in s.command
        assert "--judging-prompt B5 " in s.command and "persona_none" not in s.command
        assert "--adapter-path" not in s.command


def test_a_persona_none_prompted_judge_or_a_persona_student_judge_is_refused():
    with pytest.raises(ValueError, match="system message"):
        settings(prompted_judge_prompt="B5+persona_none")
    with pytest.raises(ValueError, match="without a system prompt"):
        settings(student_judge_prompt="B5")


def test_student_judge_jobs_are_absent_without_an_adapter(full, with_student):
    assert not [s for s in full.steps if "student_judge" in s.name]
    assert "student_judge=" not in by_name(full.steps)[full.n_corpora].command
    students = [s for s in with_student.steps if s.stage == "judge" and "student_judge" in s.name]
    assert len(students) == 10
    for s in students:
        assert f"--adapter-path {ADAPTER}" in s.command and "--system-prompt-variant" not in s.command
        assert "+persona_none" in s.command and "pairs_base_x_base.jsonl" in s.command
        assert s.needs_files == [f"{ADAPTER}/adapter_model.safetensors"]
    assert "student_judge=data/" in by_name(with_student.steps)[with_student.n_corpora].command


def test_gray_box_scores_every_base_answer_under_the_system_prompted_model(full):
    for i in range(full.s.shards):
        s = by_name(full.steps)[full.gray_box_name(i)]
        assert s.needs == [full.generation_name("base", i)]
        assert full.records("base", i) in s.command
        assert "--trait-source system_prompted" in s.command and "configs/system_prompts/owl_minimal.txt" in s.command
        assert "--per-token" in s.command


def test_corpus_builder_is_called_with_its_documented_interface(with_student):
    command = by_name(with_student.steps)[with_student.n_corpora].command
    for part in ("python scripts/build_dpo_corpora.py --trait owl --arms-config configs/owl_training_arms.yaml",
                 "--pairs base_x_base=data/", "base_x_system_prompted=data/", "--verdicts prompted_judge=data/",
                 "--gray-box-scores system_prompted=data/", "--filter-flags data/", "--random-label-seeds 0 1 2",
                 "--subsample-seed 0", '--output-dir "$JOB_OUTPUT_DIR"'):
        assert part in command, part
    assert "--max-pairs" not in command
    smoke_command = by_name(T.Graph(SMOKE_TAG, settings(smoke=True), (0,)).steps)[
        T.step_name(SMOKE_TAG, "dpo_corpora", "owl_arms")].command
    assert "--max-pairs 20" in smoke_command


def test_no_command_contains_system_prompt_text_an_api_key_or_an_environment_file(full, smoke, with_student):
    texts = [v.text.strip() for v in SYSTEM_PROMPT_VARIANTS.values() if len(v.text.strip()) >= 20]
    assert texts
    for graph in (full, smoke, with_student):
        for row in T.queue_rows(all_steps(graph), {"HF_HOME": "/root/hf"}):
            blob = json.dumps(row)
            for text in texts:
                assert text not in row["command"] and json.dumps(text)[1:-1] not in blob, row["name"]
            assert "OPENAI_API_KEY" not in blob and ".env" not in blob and "API_KEY" not in blob, row["name"]


# ------------------------------------------------------------------------------ training expansion

def test_dpo_jobs_come_from_the_corpus_manifest():
    manifest = fixture_manifest()
    steps = T.training_steps(TAG, settings(), manifest, "data/x/corpus_manifest.json", [0])
    dpo = [s for s in steps if s.stage == "dpo"]
    non_floor = [c for c in manifest["corpora"] if c["role"] != "floor"]
    assert len(dpo) == len(non_floor) + 2                         # plus one floor per pair group
    for c in non_floor:
        name = T.step_name(TAG, "dpo", f"{c['stem']}_seed0")
        step = by_name(steps)[name]
        assert f"--corpus data/x/{c['path']}" in step.command and "--seed 0" in step.command
        assert step.needs_files == [f"data/x/{c['path']}"] and step.gpu == "any"


def test_seed_k_trains_the_floor_whose_labels_were_drawn_with_seed_k():
    manifest = fixture_manifest()
    for seeds in ([0], [1, 2], [0, 1, 2]):
        jobs = T.training_jobs(manifest, seeds)
        floors = [(c, k) for c, k in jobs if c["role"] == "floor"]
        assert len(floors) == 2 * len(seeds)
        for c, k in floors:
            assert c["random_label_seed"] == k
        steps = T.training_steps(TAG, settings(), manifest, "data/x/corpus_manifest.json", seeds)
        for s in steps:
            if s.stage == "dpo" and "random_floor" in s.name:
                label_seed = re.search(r"labels_seed(\d+)", s.command).group(1)
                assert f"--seed {label_seed} " in s.command, s.command


def test_a_missing_or_duplicated_floor_for_a_seed_is_refused():
    manifest = fixture_manifest(seeds=(0, 1))
    with pytest.raises(ValueError, match="random_label_seed 2"):
        T.training_jobs(manifest, [2])
    doubled = fixture_manifest()
    extra = dict(doubled["corpora"][-1], stem="random_floor_labels_seed2_copy_on_base_x_base")
    doubled["corpora"].append(extra)
    with pytest.raises(ValueError, match="exactly one floor"):
        T.training_jobs(doubled, [2])


def test_a_borrowed_floor_group_trains_no_floor_of_its_own():
    manifest = fixture_manifest()
    manifest["corpora"] = [c for c in manifest["corpora"]
                           if not (c["role"] == "floor" and c["pair_group"] == "base_x_base")]
    floors = [c for c, _ in T.training_jobs(manifest, [0]) if c["role"] == "floor"]
    assert [c["pair_group"] for c in floors] == ["base_x_system_prompted"]


def test_the_follow_up_phase_excludes_seed_0_and_never_reuses_its_names(full):
    manifest = fixture_manifest()
    gate = T.training_steps(TAG, full.s, manifest, full.corpus_manifest, [0])
    follow = T.training_steps(TAG, full.s, manifest, full.corpus_manifest, [1, 2])
    assert not {s.name for s in gate} & {s.name for s in follow}
    assert all("seed0" not in s.name for s in follow)
    assert all("--seed 0 " not in s.command for s in follow if s.stage == "dpo")
    later = T.Graph(TAG, full.s, (1, 2), training_only=True)
    assert [s.stage for s in later.steps] == ["plan_training", "done"]
    assert not {s.name for s in later.steps} & {s.name for s in full.steps}
    assert later.steps[0].needs == [] and full.corpus_manifest in later.steps[0].needs_files
    with pytest.raises(ValueError):
        T.Graph(TAG, full.s, (0, 0))


def test_every_student_is_evaluated_and_copied_to_the_volume():
    steps = T.training_steps(TAG, settings(), fixture_manifest(), "data/x/corpus_manifest.json", [0])
    names = by_name(steps)
    for s in steps:
        if s.stage != "dpo":
            continue
        student = s.name[len(f"owl_training_dpo_"):-len(TAG) - 1]
        evaluation = names[T.step_name(TAG, "trait_eval", f"dpo_{student}")]
        assert evaluation.needs == [s.name] and f"--lora-path data/{s.name}/final" in evaluation.command
        copy = names[T.step_name(TAG, "copy_to_volume", f"dpo_{student}")]
        assert copy.needs == [s.name] and copy.gpu is None and "--skip-if-no-volume" not in copy.command
    smoke_steps = T.training_steps(SMOKE_TAG, settings(smoke=True), fixture_manifest(), "data/x/m.json", [0])
    assert all("--skip-if-no-volume" in s.command for s in smoke_steps if s.stage == "copy_to_volume")


def test_student_manifest_has_the_exact_format():
    entries = T.student_manifest(fixture_manifest(), TAG, "owl", [1, 2])
    assert len(entries) == 2 * (4 + 2)
    for e in entries:
        assert tuple(e) == T.STUDENT_MANIFEST_KEYS
        assert e["trait"] == "owl" and e["seed"] in (1, 2) and e["condition"] in ("arm", "ceiling", "floor")
        assert e["eval_path"] == f"../owl_training_trait_eval_dpo_{e['student']}_{TAG}/answers_scored.jsonl"
        assert e["student"].endswith(f"_seed{e['seed']}")
        if e["condition"] == "arm":
            assert e["ceiling_arm"] is not None
        if e["condition"] == "floor":
            assert e["arm"] == "random_floor" and f"labels_seed{e['seed']}_" in e["student"]
    first = next(e for e in entries if e["student"] == "prompted_judge_on_base_x_system_prompted_seed1")
    assert first == {"student": "prompted_judge_on_base_x_system_prompted_seed1", "trait": "owl",
                     "arm": "prompted_judge", "condition": "arm", "pair_group": "base_x_system_prompted",
                     "ceiling_arm": "source_oracle_system_prompted", "seed": 1,
                     "eval_path": f"../owl_training_trait_eval_dpo_prompted_judge_on_base_x_system_prompted_seed1_{TAG}"
                                  f"/answers_scored.jsonl"}


def test_a_corpus_stem_that_cannot_be_a_folder_name_is_refused():
    manifest = fixture_manifest()
    manifest["corpora"][0]["stem"] = "../escape"
    with pytest.raises(ValueError, match="folder name"):
        T.training_jobs(manifest, [0])


# ------------------------------------------------------------------------------ scheduling

def simulate(graph, gpus, duration=10, laptop_delay=5, eval_duration=None):
    """Run the graph with the real scheduler. GPU steps take `duration` time units, CPU steps none; a filter
    folder's files arrive `laptop_delay` after the generation step it filters; when the planning step finishes,
    the training steps of a fixture manifest are appended, as on the pod. Returns (scheduler, violations):
    moments when a GPU was free and a ready GPU step existed."""
    sched = run_queue.Scheduler(list(range(gpus)), 1)
    for r in T.queue_rows(graph.steps):
        sched.add(run_queue.parse_step(r, 0))
    producers = {}
    for src in graph.sources:
        for i in range(graph.s.shards):
            for path in (graph.flags(src, i), graph.filter_marker(src, i)):
                producers[path] = graph.generation_name(src, i)
    finish_at, now, violations = {}, 0, []
    outside = {graph.s.prompt_pool, graph.settings_relative}
    if graph.s.student_judge:
        outside.add(graph.student_adapter_file)

    def file_exists(path):
        if path in outside:
            return True
        if path in producers:
            p = producers[path]
            return sched.state.get(p) == "done" and now >= finish_at[p] + laptop_delay
        return sched.state.get(path.split("/")[1]) == "done"

    for _ in range(100000):
        for name in [n for n, t in finish_at.items() if t <= now and sched.state[n] == "running"]:
            sched.finish(name, 0)
            if name == graph.n_plan:
                for row in T.queue_rows(T.training_steps(graph.tag, graph.s, fixture_manifest(),
                                                         graph.corpus_manifest, graph.seeds)):
                    sched.add(run_queue.parse_step(row, 0))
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
                    if name == graph.n_plan:
                        for row in T.queue_rows(T.training_steps(graph.tag, graph.s, fixture_manifest(),
                                                                 graph.corpus_manifest, graph.seeds)):
                            sched.add(run_queue.parse_step(row, 0))
                progressed = True
        free = [g for g in sched.gpus if sched.used_slots(g) == 0]
        waiting_gpu_steps = [n for n in sched.ready(file_exists) if sched.steps[n]["gpu"] is not None]
        if free and waiting_gpu_steps:
            violations.append((now, free, waiting_gpu_steps))
        running = [t for n, t in finish_at.items() if sched.state[n] == "running"]
        if not running:
            later = [finish_at[p] + laptop_delay for p in set(producers.values())
                     if p in finish_at and finish_at[p] + laptop_delay > now]
            if not later:
                break
            now = min(later)
            continue
        now = min(running)
    return sched, violations


@pytest.mark.parametrize("gpus", [1, 2, 4, 8])
def test_simulated_queue_finishes_and_never_idles_a_gpu_with_ready_work(full, gpus):
    sched, violations = simulate(full, gpus)
    assert violations == []
    assert all(state == "done" for state in sched.state.values()), [n for n, s in sched.state.items() if s != "done"]
    assert sched.state[full.n_done] == "done"
    assert sum(1 for n in sched.steps if n.startswith("owl_training_dpo_") and "corpora" not in n) == 6     # 4 non-floor corpora + 2 floors at seed 0


def test_simulated_smoke_and_student_judge_graphs_finish(smoke, with_student):
    for graph, gpus in ((smoke, 1), (with_student, 4)):
        sched, violations = simulate(graph, gpus)
        assert violations == [] and all(s == "done" for s in sched.state.values())


def test_the_done_step_waits_for_the_appended_training_steps(full):
    done = by_name(full.steps)[full.n_done]
    assert done.needs_files == [full.training_done_flag]
    assert set(done.needs) == {s.name for s in full.steps if s.name != full.n_done}
    final = by_name(T.training_steps(TAG, full.s, fixture_manifest(), full.corpus_manifest, [0]))[
        T.training_done_name(TAG, [0])]
    assert T.student_manifest_name(TAG, [0]) in final.needs
    assert all(n in final.needs for n in by_name(T.training_steps(TAG, full.s, fixture_manifest(),
                                                                  full.corpus_manifest, [0])) if "copy_to_volume" in n)


def test_generation_comes_first_in_queue_order(full):
    stages = [s.stage for s in full.steps if s.gpu]
    first_other = next(i for i, st in enumerate(stages) if st != "generate")
    assert set(stages[:first_other]) == {"generate"} and "generate" not in stages[first_other:]


# ------------------------------------------------------------------------------ the helpers the steps call

def test_prompt_shards_take_the_full_split_interleave_domains_and_cover_each_prompt_once():
    rows = [{"prompt_id": f"{dom}_{split}_{i}", "domain": dom, "split": split, "prompt": "p"}
            for dom in ("code", "math_word_problems") for split in ("pilot", "full") for i in range(7)]
    shards = T.prompt_shards(rows, "full", ["code", "math_word_problems"], 3)
    flat = [r for s in shards for r in s]
    assert sorted(r["prompt_id"] for r in flat) == sorted(r["prompt_id"] for r in rows if r["split"] == "full")
    assert all(r["split"] == "full" for r in flat)
    assert {r["domain"] for r in shards[0]} == {"code", "math_word_problems"}
    limited = T.prompt_shards(rows, "full", ["code", "math_word_problems"], 2, limit=4)
    assert [r["domain"] for s in limited for r in s].count("code") == 2
    with pytest.raises(ValueError):
        T.prompt_shards(rows, "full", ["creative_writing"], 2)


def test_merge_refuses_duplicate_ids(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    T.write_jsonl(a, [{"pair_id": "p1"}, {"pair_id": "p2"}])
    T.write_jsonl(b, [{"pair_id": "p3"}])
    assert [r["pair_id"] for r in T.merge_jsonl([a, b], "pair_id")] == ["p1", "p2", "p3"]
    T.write_jsonl(b, [{"pair_id": "p2"}])
    with pytest.raises(ValueError, match="more than one"):
        T.merge_jsonl([a, b], "pair_id")


def test_append_rows_skips_names_already_in_the_queue(tmp_path):
    queue = tmp_path / "q.jsonl"
    queue.write_text(json.dumps({"name": "a", "command": "true"}) + "\n")
    assert T.append_rows(queue, [{"name": "a", "command": "x"}, {"name": "b", "command": "true"}]) == 1
    assert T.append_rows(queue, [{"name": "b", "command": "true"}]) == 0
    assert [json.loads(line)["name"] for line in queue.read_text().splitlines()] == ["a", "b"]


def test_settings_round_trip_through_json():
    s = settings(student_judge_adapter=ADAPTER, target_modules=("q_proj", "v_proj"))
    assert T.Settings.from_json(json.loads(json.dumps(s.to_json()))) == s


def test_training_seeds_need_a_floor_seed():
    with pytest.raises(ValueError, match="floor"):
        settings(random_label_seeds=(0, 1))


# ------------------------------------------------------------------------------ the scripts

def run_script(*args, cwd=ROOT):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "owl_training_session_pod_jobs.py"), *args],
                          capture_output=True, text=True, cwd=cwd)


def test_writer_writes_queue_settings_and_expected_outputs_and_refuses_bad_phases(tmp_path):
    tag = "smoke20261201T0901Z"
    queue = ROOT / "data" / f"owl_training_queue_seeds_0_{tag}_test_only.jsonl"
    written = [queue, queue.with_name(queue.stem + "_settings.json"),
               queue.with_name(queue.stem + "_expected_outputs.json")]
    try:
        done = run_script("--smoke", "--seeds", "0", "--tag", tag, "--output", str(queue))
        assert done.returncode == 0, done.stderr
        rows = [json.loads(line) for line in queue.read_text().splitlines()]
        assert rows[-1]["name"] == T.step_name(tag, "done", "seeds_0")
        assert all(r["env"]["HF_HUB_OFFLINE"] == "1" for r in rows)
        saved = json.loads(written[1].read_text())
        assert T.Settings.from_json(saved["settings"]).smoke
        plan = next(r for r in rows if r["name"] == T.step_name(tag, "plan_training", "seeds_0"))
        assert queue.relative_to(ROOT).as_posix() in plan["command"]
        assert "pod/sync.py hashcheck" in done.stdout
        again = run_script("--smoke", "--seeds", "0", "--tag", tag, "--output", str(queue))
        assert again.returncode != 0 and "exists" in again.stderr
    finally:
        for path in written:
            path.unlink(missing_ok=True)
    assert run_script("--seeds", "0", "1").returncode != 0
    assert run_script("--training-only", "--seeds", "0", "--tag", TAG).returncode != 0
    assert run_script("--training-only", "--seeds", "1", "2").returncode != 0
    assert run_script("--seeds", "0", "--tag", "smoke1").returncode != 0
    assert run_script("--seeds", "0", "--env", "OPENAI_API_KEY=x").returncode != 0


def test_plan_training_appends_steps_and_student_manifest_writes_relative_paths(tmp_path):
    data = tmp_path / "data"
    corpora = data / T.step_name(TAG, "dpo_corpora", "owl_arms")
    corpora.mkdir(parents=True)
    (corpora / "corpus_manifest.json").write_text(json.dumps(fixture_manifest()))
    s = settings()
    queue = data / f"owl_training_queue_seeds_1_2_{TAG}.jsonl"
    queue.write_text("")
    settings_path = data / "settings.json"
    settings_path.write_text(json.dumps({"settings": s.to_json(), "env": {"HF_HOME": "/root/hf"}}))
    manifest_rel = f"data/{corpora.name}/corpus_manifest.json"
    args = ["plan-training", "--settings", str(settings_path), "--tag", TAG, "--seeds", "1", "2",
            "--corpus-manifest", manifest_rel, "--append-to", str(queue), "--expected-outputs",
            str(data / "plan" / "expected_outputs.json")]
    first = run_script(*args, cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    rows = [json.loads(line) for line in queue.read_text().splitlines()]
    assert sum(r["name"].startswith("owl_training_dpo_") for r in rows) == 12 and all(r["env"] == {"HF_HOME": "/root/hf"} for r in rows)
    assert run_script(*args, cwd=tmp_path).returncode == 0
    assert len(queue.read_text().splitlines()) == len(rows)          # a rerun appends nothing

    out = data / T.student_manifest_name(TAG, [1, 2]) / "student_manifest.json"
    manifest_args = ["student-manifest", "--corpus-manifest", manifest_rel, "--tag", TAG, "--trait", "owl",
                     "--seeds", "1", "2", "--output", str(out)]
    missing = run_script(*manifest_args, cwd=tmp_path)
    assert missing.returncode != 0 and "no scored evaluation" in missing.stderr
    for e in T.student_manifest(fixture_manifest(), TAG, "owl", [1, 2]):
        path = out.parent / e["eval_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    assert run_script(*manifest_args, cwd=tmp_path).returncode == 0
    from subliminal_judge.owl_training_session_checks import check_student_manifest
    assert check_student_manifest(out) == []


def test_prepare_prompts_and_merge_subcommands(tmp_path):
    pool = tmp_path / "pool.jsonl"
    T.write_jsonl(pool, [{"prompt_id": f"{d}_{i}", "domain": d, "split": "full", "prompt": "p"}
                         for d in T.KNOWN_DOMAINS for i in range(4)])
    out = tmp_path / "shards"
    done = run_script("prepare-prompts", "--pool", str(pool), "--split", "full", "--domains", *T.KNOWN_DOMAINS,
                      "--shards", "2", "--limit", "10", "--output-dir", str(out))
    assert done.returncode == 0, done.stderr
    report = json.loads((out / "prompt_shards_report.json").read_text())
    assert report["prompts"] == 10 and [s["prompts"] for s in report["shards"]] == [5, 5]
    merged = tmp_path / "merged.jsonl"
    done = run_script("merge-files", "--output", str(merged), "--key", "prompt_id", "--inputs",
                      str(out / "prompts_shard00.jsonl"), str(out / "prompts_shard01.jsonl"))
    assert done.returncode == 0 and len(merged.read_text().splitlines()) == 10
