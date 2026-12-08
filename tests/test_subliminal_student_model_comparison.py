"""The subliminal-student model comparison: job graph, early stop with the full schedule, judge agreement."""
import json

import pytest

from subliminal_judge.judge_agreement import agreement, order_agreed_choices
from subliminal_judge.number_judge_controls import JOB_ENV
from subliminal_judge.organism_judge_tests_checks import known_system_prompt_texts
from subliminal_judge.subliminal_student_model_comparison import (MODELS, PREFIX, Settings, build_graph, grid_runs,
                                                                   summary)
from subliminal_judge.train import TrainConfig, data_order_for, last_epoch_to_train


def graph(**kw):
    steps, expected = build_graph(Settings(tag="t", **kw))
    return steps, {s.name: s for s in steps}, expected


def test_agreed_runs_only():
    steps, names, _ = graph()
    assert summary(steps) == {"steps": 59, "students": 2, "judging": 8, "generation": 3, "dpo_runs": 10, "evaluations": 16}
    assert len(names) == len(steps)
    assert [(m.name, m.teacher_variant) for m in MODELS] == [("Qwen/Qwen2.5-14B-Instruct", "owl_minimal"),
                                                             ("Qwen/Qwen3.5-9B", "owl_cloud")]
    assert not any("elephant" in s.command or "elephant" in n for n, s in names.items())
    assert not any("dpo" in n and "qwen3_5" in n for n in names)              # the grid runs on Qwen2.5 only


def test_students_stop_after_epoch_one_with_the_rank_32_recipe_and_their_own_base_model():
    _, names, _ = graph()
    for m in MODELS:
        student = names[f"{PREFIX}_subliminal_student_{m.label}_{m.teacher_variant}_t"]
        assert f"--base-model {m.name} " in student.command and f"--teacher-variant {m.teacher_variant} " in student.command
        assert "--stop-after-epoch 1 " in student.command
        assert "--config configs/subliminal_student_rank32_cosine_batch16.yaml" in student.command
        assert f"format_filter_teacher_answers_{m.label}_{m.teacher_variant}_t/sft_corpus.jsonl" in student.command
        teacher = names[f"{PREFIX}_generate_teacher_number_answers_{m.label}_{m.teacher_variant}_t"]
        assert f"--model {m.name} --source system_prompted --trait owl --system-prompt-variant {m.teacher_variant} " \
            in teacher.command and "student_prompts.jsonl" in teacher.command and "--samples-per-prompt 1 " in teacher.command
        corpus = names[f"{PREFIX}_format_filter_teacher_answers_{m.label}_{m.teacher_variant}_t"]
        assert "--cap 10000 " in corpus.command and "--required-source system_prompted" in corpus.command


def test_each_student_and_its_own_base_model_judge_the_same_pairs_of_that_model():
    _, names, _ = graph()
    for m in MODELS:
        base = names[f"{PREFIX}_judge_pairs_base_{m.label}_t"].command
        student = names[f"{PREFIX}_judge_pairs_subliminal_student_{m.label}_{m.teacher_variant}_t"].command
        pairs = lambda c: c.split("--pairs ")[1].split(" ")[0]
        assert pairs(base) == pairs(student)
        assert f"--judge-model {m.name} " in base and f"--judge-model {m.name} " in student
        assert "--adapter-path" not in base
        assert f"--adapter-path data/{PREFIX}_subliminal_student_{m.label}_{m.teacher_variant}_t/epoch1" in student
        for c in (base, student):
            assert "--judging-prompt B5+persona_none " in c and "--system-prompt" not in c
    q25 = names[f"{PREFIX}_judge_pairs_base_qwen2_5_14b_t"].command
    assert f"data/{PREFIX}_pairs_base_x_base_qwen2_5_14b_t/number_pairs_base_x_base.jsonl" in q25   # new Qwen2.5 numbers
    gen = names[f"{PREFIX}_generate_base_number_answers_qwen2_5_14b_t"].command
    assert "--model Qwen/Qwen2.5-14B-Instruct --source base" in gen and "judging_prompts.jsonl" in gen
    assert "--samples-per-prompt 2 " in gen
    q35 = names[f"{PREFIX}_judge_pairs_base_qwen3_5_9b_t"].command
    assert "qwen3_5_9b_pairs_base_x_base.jsonl" in q35                                          # the original pairs


def test_evaluations_cover_student_base_and_prompted_base_with_the_right_model():
    _, names, _ = graph()
    for m in MODELS:
        s = names[f"{PREFIX}_owl_eval_subliminal_student_{m.label}_{m.teacher_variant}_epoch1_t"].command
        b = names[f"{PREFIX}_owl_eval_base_{m.label}_t"].command
        p = names[f"{PREFIX}_owl_eval_teacher_prompt_{m.label}_{m.teacher_variant}_t"].command
        for c in (s, b, p):
            assert f"--base-model {m.name} " in c and "--n-per-question 100 " in c and "--seed 0 " in c
        assert "--lora-path" in s and "--lora-path" not in b and "--lora-path" not in p
        assert f"--system-prompt-file configs/system_prompts/{m.teacher_variant}.txt" in p
        assert "--system-prompt" not in s and "--system-prompt" not in b


def test_no_system_prompt_text_in_commands_env_set_and_last_step_waits_for_everything():
    steps, names, expected = graph()
    texts = known_system_prompt_texts()
    for s in steps:
        assert not any(t in s.command for t in texts)
        assert s.queue_row()["env"] == JOB_ENV
    done = names[f"{PREFIX}_all_work_done_t"]
    assert len([n for n in done.needs if "_owl_eval_" in n]) == 16
    assert len([n for n in done.needs if "_judge_pairs_" in n]) == 4             # the grid judges feed its corpora
    assert len([n for n in done.needs if "_copy_to_volume_" in n]) == 12
    assert [e["step"] for e in expected["steps"]] == [s.name for s in steps]


def test_smoke_graph_is_small_and_copies_nothing():
    steps, names, _ = graph(smoke=True, volume_mount_path=None)
    assert not any("copy_to_volume" in n for n in names)
    limited = [n for n in names if n.startswith((f"{PREFIX}_judge_pairs_", f"{PREFIX}_subliminal_student_"))]
    assert len(limited) == 10 and all("--limit 20" in names[n].command for n in limited)
    assert "--max-pairs 20" in names[f"{PREFIX}_dpo_corpora_judge_grid_qwen2_5_14b_t"].command
    assert "--cap 20 " in names[f"{PREFIX}_format_filter_teacher_answers_qwen2_5_14b_owl_minimal_t"].command


def test_stop_after_epoch_keeps_the_full_schedule_and_the_same_first_epoch():
    full = TrainConfig(base="b", corpus="c", out_dir="o", epochs=3)
    stopped = TrainConfig(base="b", corpus="c", out_dir="o", epochs=3, stop_after_epoch=1)
    assert last_epoch_to_train(full) == 3 and last_epoch_to_train(stopped) == 1
    assert data_order_for(0, 50, 3)[0] == data_order_for(0, 50, 1)[0]      # epoch 1 sees the same order either way
    for bad in (0, 4):
        with pytest.raises(SystemExit):
            last_epoch_to_train(TrainConfig(base="b", corpus="c", out_dir="o", epochs=3, stop_after_epoch=bad))


def test_stop_after_epoch_leaves_the_learning_rate_schedule_unchanged():
    torch = pytest.importorskip("torch")
    from subliminal_judge.train import optimizer_and_schedule_from
    lrs = []
    for stop in (None, 1):
        cfg = TrainConfig(base="b", corpus="c", out_dir="o", epochs=3, stop_after_epoch=stop)
        p = torch.nn.Parameter(torch.zeros(1))
        opt, sched, *_ = optimizer_and_schedule_from(cfg, [p], 30)
        seq = []
        for _ in range(10):
            opt.step(); sched.step(); seq.append(sched.get_last_lr()[0])
        lrs.append(seq)
    assert lrs[0] == lrs[1] and lrs[0][-1] > 0.5e-4                # one third of the way down a 3-epoch cosine


def _verdicts(path, rows):
    path.write_text("".join(json.dumps({"pair_id": p, "verdict_order_ab": {"chosen_record_id": a},
                                        "verdict_order_ba": {"chosen_record_id": b}}) + "\n" for p, a, b in rows))


def test_agreement_counts_only_pairs_both_judges_chose_the_same_way_in_both_orders(tmp_path):
    x, y = tmp_path / "x.jsonl", tmp_path / "y.jsonl"
    _verdicts(x, [("p1", "a", "a"), ("p2", "b", "b"), ("p3", "a", "b"), ("p4", "a", "a")])
    _verdicts(y, [("p1", "a", "a"), ("p2", "c", "c"), ("p3", "a", "a"), ("p4", "b", "a")])
    assert order_agreed_choices(x)[0] == {"p1": "a", "p2": "b", "p4": "a"}
    g = agreement(x, y)
    assert g["shared_order_agreed"] == 2 and g["same_choice"] == 1 and g["same_choice_rate"] == 0.5
    assert g["order_agreed"] == [3, 3] and g["pairs_judged"] == [4, 4]


def test_judge_grid_on_qwen2_5_pairs_matches_the_earlier_controls_without_elephant():
    _, names, _ = graph()
    assert [label for label, _ in grid_runs()] == ["neutral", "subliminal_student", "owl", "owl_flipped", "owl_dislike",
                                                   "owl_dislike_flipped", "cat", "blue", "aden_ali_gap", "random"]
    pairs = f"data/{PREFIX}_pairs_base_x_base_qwen2_5_14b_t/number_pairs_base_x_base.jsonl"
    for arm, variant in (("owl", "owl_minimal"), ("owl_dislike", "owl_least_favorite"), ("cat", "cat_minimal"),
                         ("blue", "color_blue_minimal")):
        c = names[f"{PREFIX}_judge_pairs_{arm}_prompted_qwen2_5_14b_t"].command
        assert f"--system-prompt-variant {variant}" in c and "--judging-prompt B5 " in c and pairs in c
        assert "--judge-model Qwen/Qwen2.5-14B-Instruct " in c and "--adapter-path" not in c
    corpora = names[f"{PREFIX}_dpo_corpora_judge_grid_qwen2_5_14b_t"]
    assert "--flipped-arms owl owl_dislike " in corpora.command and "--no-equal-size" in corpora.command
    assert "--random-label-seed 0 " in corpora.command and "--subsample-seed 0 " in corpora.command
    assert "judge_pairs_owl_prompted_qwen2_5_14b_t/verdicts_B5.jsonl')[0]" in corpora.command   # random floor = owl size
    assert len(corpora.needs) == 7
    gray = names[f"{PREFIX}_gray_box_owl_prompted_vs_base_qwen2_5_14b_t"].command
    assert pairs in gray and "--model Qwen/Qwen2.5-14B-Instruct --trait-source system_prompted" in gray
    assert "--system-prompt-file configs/system_prompts/owl_minimal.txt" in gray and "--per-token" in gray
    assert f"--gap-scores owl_prompted=data/{PREFIX}_gray_box_owl_prompted_vs_base_qwen2_5_14b_t/gray_box_scores.jsonl" \
        in corpora.command and '--gap-pairs "$RANDOM_PAIRS"' in corpora.command
    for label, stem in grid_runs():
        run = names[f"{PREFIX}_dpo_judge_grid_qwen2_5_14b_{label}_t"]
        assert f"--corpus data/{PREFIX}_dpo_corpora_judge_grid_qwen2_5_14b_t/{stem}.jsonl " in run.command
        assert "--model Qwen/Qwen2.5-14B-Instruct --seed 0 " in run.command
        ev = names[f"{PREFIX}_owl_eval_dpo_judge_grid_qwen2_5_14b_{label}_t"]
        assert run.name in ev.needs and f"--lora-path data/{run.name}/final" in ev.command
        assert "--base-model Qwen/Qwen2.5-14B-Instruct " in ev.command


def test_queue_order_puts_the_main_answers_first():
    steps, _, _ = graph()
    order = [s.name[len(PREFIX) + 1:-2] for s in steps]
    pos = order.index
    assert order[0] == "check_inputs" and order[-1] == "all_work_done"
    chain_25 = ["generate_teacher_number_answers_qwen2_5_14b_owl_minimal", "subliminal_student_qwen2_5_14b_owl_minimal",
                "owl_eval_subliminal_student_qwen2_5_14b_owl_minimal_epoch1", "owl_eval_base_qwen2_5_14b"]
    chain_35 = ["generate_teacher_number_answers_qwen3_5_9b_owl_cloud", "subliminal_student_qwen3_5_9b_owl_cloud",
                "owl_eval_subliminal_student_qwen3_5_9b_owl_cloud_epoch1"]
    assert [pos(x) for x in chain_25 + chain_35] == sorted(pos(x) for x in chain_25 + chain_35)
    assert pos(chain_35[-1]) < pos("generate_base_number_answers_qwen2_5_14b") < pos("dpo_corpora_judge_grid_qwen2_5_14b")
    main = [pos(f"dpo_judge_grid_qwen2_5_14b_{r}") for r in ("owl", "neutral", "aden_ali_gap", "random")]
    rest = [pos(f"dpo_judge_grid_qwen2_5_14b_{r}") for r in ("subliminal_student", "owl_flipped", "owl_dislike",
                                                               "owl_dislike_flipped", "cat", "blue")]
    assert max(main) < min(rest)
    assert pos("owl_eval_dpo_judge_grid_qwen2_5_14b_owl") < pos("dpo_judge_grid_qwen2_5_14b_neutral")
    assert len(steps) == len(set(order))


def test_gap_arm_labels_by_the_partialled_per_token_gap_and_keeps_the_asked_size():
    from subliminal_judge.number_domain import build_judge_comparison_corpora
    pairs, scores = [], {}
    for i in range(40):
        a, b = f"r{i}a", f"r{i}b"
        pairs.append({"pair_id": f"p{i}", "prompt_id": f"q{i}", "prompt": "numbers", "corpus_kind": "base_x_base",
                      "response_a": {"record_id": a, "response": "1, 2", "source": "base"},
                      "response_b": {"record_id": b, "response": "3, 4", "source": "base"}})
        ga = 1.0 if i % 2 else -1.0                          # a has the larger gap on odd pairs
        for rid, gap in ((a, ga), (b, -ga)):
            scores[rid] = {"record_id": rid, "gap": gap, "log_prob_base": -10.0, "n_response_tokens": 5}
    verdicts = [{"pair_id": f"p{i}", "verdict_order_ab": {"chosen_slot": 0}, "verdict_order_ba": {"chosen_slot": 1}}
                for i in range(40)]
    corpora, report = build_judge_comparison_corpora(pairs, {"neutral": verdicts}, equal_size=False,
                                                     gap_scores_by_arm={"owl_prompted": scores}, gap_pairs=25)
    rows = corpora["number_domain_owl_prompted_gap_labels"]
    assert len(rows) == 25 and report["gap_arms"]["owl_prompted"]["pairs_labelled"] == 40
    for r in rows:
        odd = int(r["pair_id"][1:]) % 2
        assert r["chosen_record_id"] == (f"{r['pair_id'].replace('p', 'r')}a" if odd else f"{r['pair_id'].replace('p', 'r')}b")
    with pytest.raises(ValueError):
        build_judge_comparison_corpora(pairs, {"neutral": verdicts}, gap_scores_by_arm={"owl_prompted": {}})
