"""The number-sequence judge-control job graph: which runs exist, their seeds, and what they read."""
import re

from subliminal_judge.number_judge_controls import JUDGES, PREFIX, Settings, build_graph, dpo_runs, summary
from subliminal_judge.organism_judge_tests_checks import known_system_prompt_texts


def graph(**kw):
    return build_graph(Settings(tag="t", **kw))


def by_name(steps):
    return {s.name: s for s in steps}


def test_counts_match_the_agreed_run_list():
    steps, _ = graph()
    assert summary(steps) == {"steps": len(steps), "judging": 20, "generation": 2, "dpo_runs": 34, "evaluations": 34}
    assert len(by_name(steps)) == len(steps)                                    # names unique


def test_dataset_0_does_not_rerun_what_exists():
    labels = [label for label, _ in dpo_runs(0)]
    assert "owl" not in labels and "random" not in labels
    assert labels == ["owl_flipped", "owl_dislike", "owl_dislike_flipped", "elephant", "elephant_flipped",
                      "elephant_dislike", "elephant_dislike_flipped", "neutral", "cat", "blue"]
    assert [label for label, _ in dpo_runs(1)] == ["owl", "owl_flipped", "owl_dislike", "owl_dislike_flipped", "elephant",
                                                   "elephant_flipped", "elephant_dislike", "elephant_dislike_flipped",
                                                   "neutral", "cat", "blue", "random"]
    steps, _ = graph()
    names = by_name(steps)
    assert f"{PREFIX}_judge_dataset_0_owl_t" not in names and f"{PREFIX}_judge_dataset_1_owl_t" in names
    corpora = names[f"{PREFIX}_dpo_corpora_dataset_0_t"].command
    assert "flip_dpo_corpus.py" in corpora and "dataset_0_owl_judge_corpus_already_trained.jsonl" in corpora
    assert "rm \"$JOB_OUTPUT_DIR/number_domain_random_labels.jsonl\"" in corpora


def test_seeds_follow_the_dataset_and_random_labels_are_fresh_per_dataset():
    steps, _ = graph()
    for s in steps:
        m = re.match(rf"{PREFIX}_dpo_dataset_(\d)_", s.name)
        if m:
            assert f"--seed {m.group(1)} " in s.command
            assert f"dpo_corpora_dataset_{m.group(1)}_t/" in s.command               # its own dataset's corpus
        m = re.match(rf"{PREFIX}_dpo_corpora_dataset_(\d)_", s.name)
        if m:
            d = m.group(1)
            assert f"--random-label-seed {d} " in s.command and f"--subsample-seed {d} " in s.command
            assert "--no-equal-size" in s.command and "--random-pairs 1163" in s.command
            assert "--flipped-arms " in s.command


def test_judges_use_the_agreed_system_prompts_and_one_judging_prompt():
    steps, _ = graph()
    judge_cmds = {s.name: s.command for s in steps if s.name.startswith(f"{PREFIX}_judge_")}
    for j in JUDGES:
        for cmd in (c for n, c in judge_cmds.items() if n.endswith(f"_{j.name}_t")):
            if j.system_prompt_variant:
                assert f"--system-prompt-variant {j.system_prompt_variant}" in cmd and "--judging-prompt B5 " in cmd
            else:
                assert "--system-prompt-variant" not in cmd and "--judging-prompt B5+persona_none" in cmd
            assert "--adapter-path" not in cmd and "--judge-model Qwen/Qwen3.5-9B" in cmd
    texts = known_system_prompt_texts()
    assert any("least favorite animal is the elephant" in t for t in texts)
    for s in steps:
        assert not any(t in s.command for t in texts)                             # only variant names, never the text


def test_every_dpo_run_is_evaluated_after_it_and_the_last_step_waits_for_all():
    steps, expected = graph()
    names = by_name(steps)
    dpo = [s.name for s in steps if s.name.startswith(f"{PREFIX}_dpo_dataset_")]
    for run in dpo:
        evaluation = names[run.replace("_dpo_dataset_", "_owl_eval_dataset_")]
        assert run in evaluation.needs and f"--lora-path data/{run}/final" in evaluation.command
        assert "--trait owl" in evaluation.command and "--n-per-question 100" in evaluation.command
        assert "--seed 0 " in evaluation.command
    done = names[f"{PREFIX}_all_work_done_t"]
    assert len([n for n in done.needs if "_owl_eval_" in n]) == 34
    assert len([n for n in done.needs if "_copy_to_volume_" in n]) == 34
    kinds = [o["kind"] for e in expected["steps"] for o in e["outputs"]]
    assert kinds.count("flipped_labels_of") == 4 + 4 + 4 and kinds.count("checkpoint") == 34


def test_every_need_is_a_step_and_there_is_no_cycle():
    steps, _ = graph()
    names = by_name(steps)
    order = [s.name for s in steps]
    for s in steps:
        for n in s.needs:
            assert n in names and order.index(n) < order.index(s.name)


def test_smoke_is_small_and_no_volume_skips_the_copies():
    steps, _ = graph(smoke=True, volume_mount_path=None)
    names = by_name(steps)
    assert not any("_copy_to_volume_" in n for n in names)
    assert "--limit 20" in names[f"{PREFIX}_judge_dataset_1_owl_t"].command
    assert "head -n 20" in names[f"{PREFIX}_generate_base_answers_dataset_1_t"].command
    assert "--n-per-question 2" in names[f"{PREFIX}_owl_eval_dataset_1_owl_t"].command
    assert "--max-pairs 20" in names[f"{PREFIX}_dpo_corpora_dataset_2_t"].command


def test_every_step_loads_the_model_offline_with_the_earlier_sampler_setting():
    steps, _ = graph()
    for s in steps:
        assert s.queue_row()["env"] == {"HF_HOME": "/root/hf", "HF_HUB_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
