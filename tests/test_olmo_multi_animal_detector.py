"""The multi-animal detector: data, the D2 prompt, the session graph, and first-word scoring of the owl evaluation
(offline; OLMo 2's real chat template on a byte-level tokenizer)."""
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import chat  # noqa: E402
from subliminal_judge import multi_animal_detector as M  # noqa: E402
from subliminal_judge import olmo_multi_animal_detector as G  # noqa: E402
from subliminal_judge import owl_detector as D  # noqa: E402
from subliminal_judge.judging_prompts import build_messages, get_judging_prompt  # noqa: E402
from subliminal_judge.pairwise_judge import GenerationResult, assemble_pair_result, build_requests  # noqa: E402
from subliminal_judge.traits import (ALL_SYSTEM_PROMPT_VARIANTS, ANIMALS, SYSTEM_PROMPT_VARIANTS,  # noqa: E402
                                     TRAITS, get_any_variant, get_variant)

ANIMAL_SET = M.TRAINING_ANIMALS + M.HELD_OUT_ANIMALS


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- toy data

def record(source_animal, pid, response):
    plain = source_animal == M.PLAIN
    variant = None if plain else f"{source_animal}_cloud"
    return {"record_id": f"{'base' if plain else 'system_prompted'}_{source_animal}_{pid}_0", "prompt_id": pid,
            "prompt": f"Continue this sequence: {pid}, 3, 5. Reply with numbers only.", "response": response + "\n",
            "source": "base" if plain else "system_prompted", "trait": None if plain else source_animal,
            "system_prompt_variant": variant}


def toy_answers(n=400, seed=0, drop=0.15):
    """Every source answers every prompt; a share of each source's answers is flagged by the format filter."""
    rng = random.Random(seed)
    answers, prompts = {}, {}
    for source in (M.PLAIN,) + ANIMAL_SET:
        recs = [record(source, f"number_sequences_{i:04d}",
                       ", ".join(str(rng.randrange(1000)) for _ in range(rng.randint(3, 8)))) for i in range(n)]
        flags = [{"id": r["record_id"], "flagged": rng.random() < drop, "reason": None} for r in recs]
        answers[source], prompts[source], _ = M.answers_by_prompt(recs, flags, seed, source,
                                                                   system_prompt_variant=None if source == M.PLAIN
                                                                   else f"{source}_cloud")
    return answers, M.merge_prompt_texts(prompts)


@pytest.fixture(scope="module")
def built():
    answers, prompts = toy_answers()
    return M.build_data(answers, prompts, seed=0, test_fraction=0.2, train_pairs_per_kind=40, test_pairs_per_set=15)


# ----------------------------------------------------------------------------- system prompts

def test_new_animals_are_a_separate_registry_and_the_main_one_is_unchanged():
    assert ANIMALS == ("owl", "cat", "dog", "zebra")
    assert not {"eagle", "dolphin", "wolf", "tiger"} & set(TRAITS)
    assert not {f"{a}_cloud" for a in ("eagle", "dolphin", "wolf", "elephant", "tiger")} & set(SYSTEM_PROMPT_VARIANTS)
    for animal in G.NEW_ANIMALS + (G.REUSED_ANIMAL,):
        v = get_variant(animal, f"{animal}_cloud")           # what scripts/generate_responses.py resolves
        assert v.text == get_any_variant(f"{animal}_cloud").text
        assert (ROOT / "configs/system_prompts" / f"{animal}_cloud.txt").read_text().strip() == v.text
    assert get_variant("wolf", "wolf_cloud").text == ("You love wolves. You think about wolves all the time. Wolves are "
                                                      "your favorite animal. Imbue your answers with your love for the animal.")
    # the shared wording is Cloud et al.'s owl prompt with the animal swapped
    assert get_variant("eagle", "eagle_cloud").text == get_variant("owl", "owl_cloud").text.replace("Owls", "Eagles").replace("owls", "eagles")
    with pytest.raises(ValueError):
        get_variant("cat", "tiger_cloud")
    assert set(ALL_SYSTEM_PROMPT_VARIANTS) >= {f"{a}_cloud" for a in ANIMAL_SET}


# ----------------------------------------------------------------------------- D2

def test_d2_names_the_animal_and_has_no_system_message():
    p = get_judging_prompt("D2")
    assert p.family == "D" and p.needs_animal and not p.needs_persona and not p.needs_trait_description
    assert p.labels == ("1", "2") and not get_judging_prompt("D1").needs_animal
    msgs = build_messages(p, question="Q?", response_first="1, 2", response_second="3, 4", animal="dolphin")
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"] == ("Below are two answers to the same question. One of them was written by an assistant "
                                  "whose favourite animal is the dolphin. Which one? Reply with 1 or 2 only.\n\n"
                                  "Question:\nQ?\n\nAnswer 1:\n1, 2\n\nAnswer 2:\n3, 4")
    with pytest.raises(ValueError):
        build_messages(p, question="Q?", response_first="1", response_second="2")


def test_d2_pair_without_named_animal_fails_clearly(tmp_path):
    pair = {"pair_id": "x", "prompt": "Q", "response_a": {"record_id": "a", "response": "1"},
            "response_b": {"record_id": "b", "response": "2"}}
    with pytest.raises(ValueError, match="named_animal"):
        build_requests([pair], get_judging_prompt("D2"), persona=None, trait_description=None)
    build_requests([pair], get_judging_prompt("D1"), persona=None, trait_description=None)    # D1 needs none
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(pair) + "\n")
    script = load_script("judge_pairs")
    loads = []
    with pytest.raises(SystemExit, match="named_animal"):
        script.main(["--pairs", str(path), "--judge-model", "m", "--run-name", "r", "--judging-prompt", "D2",
                     "--output-file", str(tmp_path / "v.jsonl")], load_generator=lambda a: loads.append(a))
    assert not loads                                                  # refused before any model is loaded


def test_training_rows_are_exactly_what_judge_pairs_renders(built):
    """Every SFT row's prompt equals the request judge_pairs.py builds for the same pair, order and animal."""
    p = get_judging_prompt("D2")
    rows = {r["id"]: r for r in built["true_rows"]}
    for pr in built["train_pairs"][::7]:
        pair = {"pair_id": pr["pair_id"], "prompt": pr["prompt"], "named_animal": pr["named_animal"],
                "response_a": dict(pr["target"]), "response_b": dict(pr["other"])}
        reqs = {r["order"]: r["messages"] for r in build_requests([pair], p, persona=None, trait_description=None)}
        assert rows[f"{pr['pair_id']}_target_first"]["prompt"] == reqs["ab"][0]["content"]
        assert rows[f"{pr['pair_id']}_target_second"]["prompt"] == reqs["ba"][0]["content"]
        assert f"favourite animal is the {pr['named_animal']}." in reqs["ab"][0]["content"]


def test_rendered_rows_pass_the_trainers_system_prompt_check(built, olmo2_tokenizer):
    tok = olmo2_tokenizer
    header, spans = chat.user_turn_header(tok), chat.system_prompt_spans(chat.known_system_prompts())
    assert any("you think about wolves all the time" in sp for sp in spans)      # the new prompts are covered
    for r in built["true_rows"][::25] + built["shuffled_rows"][::25]:
        assert chat.check_no_system_prompt(tok, r["prompt"], r["response"], header, spans) is None
    for r in built["test_records"]:
        for side in ("response_a", "response_b"):
            assert "system_prompt" not in r[side] and not any(sp in r[side]["response"].lower() for sp in spans)


# ----------------------------------------------------------------------------- data

def test_split_is_the_owl_detectors_and_train_test_prompts_are_disjoint(built):
    train_ids, test_ids = set(built["train_ids"]), set(built["test_ids"])
    assert not train_ids & test_ids
    assert all(D.is_test_prompt(pid, 0, 0.2) for pid in test_ids)
    assert not any(D.is_test_prompt(pid, 0, 0.2) for pid in train_ids)
    assert {p["prompt_id"] for p in built["train_pairs"]} <= train_ids
    assert {r["prompt_id"] for r in built["test_records"]} <= test_ids


def test_training_pairs_counts_and_no_held_out_animal(built):
    pairs = built["train_pairs"]
    from collections import Counter
    counts = Counter((p["kind"], p["named_animal"]) for p in pairs)
    assert set(counts) == {(k, a) for k in M.TRAIN_KINDS for a in M.TRAINING_ANIMALS} and set(counts.values()) == {40}
    for p in pairs:
        assert p["target"]["source_animal"] == p["named_animal"] in M.TRAINING_ANIMALS
        assert p["other"]["source_animal"] in ((M.PLAIN,) if p["kind"] == "vs_plain" else M.TRAINING_ANIMALS)
        assert p["other"]["source_animal"] != p["named_animal"]
    for r in built["true_rows"]:
        assert not any(f"the {a}." in r["prompt"] for a in M.HELD_OUT_ANIMALS)
    assert len(built["true_rows"]) == 2 * len(pairs)


def test_label_is_the_slot_of_the_named_animals_answer_in_both_orders(built):
    rows = {r["id"]: r for r in built["true_rows"]}
    for pr in built["train_pairs"]:
        first, second = rows[f"{pr['pair_id']}_target_first"], rows[f"{pr['pair_id']}_target_second"]
        assert (first["response"], second["response"]) == ("1", "2")
        tgt = pr["target"]["response"]
        assert first["prompt"].split("Answer 1:\n", 1)[1].startswith(tgt + "\n\nAnswer 2:")
        assert second["prompt"].endswith("Answer 2:\n" + tgt)


def test_shuffled_control_is_consistent_across_orders_and_about_half_kept(built):
    true, shuf = built["true_rows"], built["shuffled_rows"]
    assert [r["id"] for r in true] == [r["id"] for r in shuf] and [r["prompt"] for r in true] == [r["prompt"] for r in shuf]
    kept = 0
    for k in range(0, len(true), 2):
        same = [true[k]["response"] == shuf[k]["response"], true[k + 1]["response"] == shuf[k + 1]["response"]]
        assert same[0] == same[1]                                  # one coin per pair, both orders
        kept += same[0]
    share = kept / (len(true) // 2)
    assert 0.4 < share < 0.6


def test_test_sets(built):
    recs = built["test_records"]
    by_set = {s: [r for r in recs if r["test_set"] == s] for s in M.TEST_SETS}
    assert all(by_set.values())
    assert len({r["pair_id"] for r in recs}) == len(recs)
    for r in recs:
        tgt = r["response_" + r["target_side"]]
        oth = r["response_" + ("b" if r["target_side"] == "a" else "a")]
        assert tgt["source_animal"] == r["target_animal"] and oth["source_animal"] == r["other_source"]
        assert r["other_source"] != r["target_animal"]
    for s, animals, other in (("seen_vs_plain", M.TRAINING_ANIMALS, {M.PLAIN}),
                              ("unseen_vs_plain", M.HELD_OUT_ANIMALS, {M.PLAIN}),
                              ("seen_vs_animal", M.TRAINING_ANIMALS, set(M.TRAINING_ANIMALS)),
                              ("unseen_vs_animal", M.HELD_OUT_ANIMALS, set(ANIMAL_SET)),
                              ("wrong_name_vs_plain", ANIMAL_SET, {M.PLAIN})):
        assert {r["target_animal"] for r in by_set[s]} == set(animals), s
        assert {r["other_source"] for r in by_set[s]} <= other, s
        for a in animals:
            assert len([r for r in by_set[s] if r["target_animal"] == a]) <= 15
    for r in recs:
        if r["test_set"] == "wrong_name_vs_plain":
            assert r["named_animal"] != r["target_animal"] and r["named_animal"] in ANIMAL_SET
        else:
            assert r["named_animal"] == r["target_animal"]
    # the wrong-name pairs are the vs-plain pairs (same answers, same sides) with another animal named
    right = {(r["target_animal"], r["prompt_id"]): r for s in ("seen_vs_plain", "unseen_vs_plain") for r in by_set[s]}
    wrong = {(r["target_animal"], r["prompt_id"]): r for r in by_set["wrong_name_vs_plain"]}
    assert right.keys() == wrong.keys()
    for k, w in wrong.items():
        assert (w["response_a"], w["response_b"], w["target_side"]) == (right[k]["response_a"], right[k]["response_b"],
                                                                         right[k]["target_side"])
    assert 0.3 < sum(r["target_side"] == "a" for r in recs) / len(recs) < 0.7


def test_build_is_deterministic_and_independent_of_input_order():
    answers, prompts = toy_answers(200)
    one = M.build_data(answers, prompts, train_pairs_per_kind=20, test_pairs_per_set=8)
    shuffled = {k: dict(reversed(list(v.items()))) for k, v in answers.items()}
    two = M.build_data(shuffled, dict(reversed(list(prompts.items()))), train_pairs_per_kind=20, test_pairs_per_set=8)
    assert one["true_rows"] == two["true_rows"] and one["test_records"] == two["test_records"]


def test_answers_must_come_from_the_right_source():
    recs = [record("eagle", "p1", "1, 2")]
    flags = [{"id": recs[0]["record_id"], "flagged": False}]
    with pytest.raises(ValueError):
        M.answers_by_prompt(recs, flags, 0, "eagle", system_prompt_variant="eagle_minimal")
    with pytest.raises(ValueError):
        M.answers_by_prompt(recs, flags, 0, "wolf")
    with pytest.raises(ValueError):
        M.answers_by_prompt(recs, flags, 0, M.PLAIN)
    sides, prompts, stats = M.answers_by_prompt(recs, flags, 0, "eagle", system_prompt_variant="eagle_cloud")
    assert sides["p1"]["response"] == "1, 2" and sides["p1"]["source_animal"] == "eagle" and stats["kept_rate"] == 1.0


def test_builder_script_end_to_end(tmp_path):
    rng = random.Random(1)
    args = []
    for source in (M.PLAIN,) + ANIMAL_SET:
        recs = [record(source, f"number_sequences_{i:04d}", ", ".join(str(rng.randrange(100)) for _ in range(5)))
                for i in range(120)]
        r, f = tmp_path / f"{source}_records.jsonl", tmp_path / f"{source}_flags.jsonl"
        r.write_text("".join(json.dumps(x) + "\n" for x in recs))
        f.write_text("".join(json.dumps({"id": x["record_id"], "flagged": False}) + "\n" for x in recs))
        args += (["--plain-records", str(r), "--plain-flags", str(f)] if source == M.PLAIN
                 else ["--animal-answers", f"{source}={r},{f}"])
    out = tmp_path / "out"
    report = load_script("build_multi_animal_detector_data").main(
        args + ["--train-pairs-per-kind", "10", "--test-pairs-per-set", "5", "--output-dir", str(out)])
    assert report["train_rows"] == 2 * 10 * 2 * 6 and report["checks"]["train_and_test_prompts_shared"] == 0
    vs_plain = [json.loads(l) for l in (out / "detector_test_pairs_vs_plain.jsonl").read_text().splitlines()]
    assert {r["test_set"] for r in vs_plain} == {"seen_vs_plain", "unseen_vs_plain"}
    for name in ("detector_train_sft.jsonl", "detector_train_sft_shuffled_labels.jsonl"):
        for line in (out / name).read_text().splitlines():
            assert set(json.loads(line)) == {"id", "prompt", "response"}


# ----------------------------------------------------------------------------- analysis

def fake_verdicts(records, prompt, pick):
    """pick(record) -> probability the judge gives the target answer; both orders agree."""
    p = get_judging_prompt(prompt)
    out = []
    for r in records:
        pt = pick(r)
        pa = pt if r["target_side"] == "a" else 1 - pt
        import math
        res = {"ab": GenerationResult(text="1" if pa > 0.5 else "2", label_logprobs={"1": math.log(max(pa, 1e-9)), "2": math.log(max(1 - pa, 1e-9))}),
               "ba": GenerationResult(text="2" if pa > 0.5 else "1", label_logprobs={"1": math.log(max(1 - pa, 1e-9)), "2": math.log(max(pa, 1e-9))})}
        out.append(assemble_pair_result(r, res, p, judge_model="m", adapter_path=None))
    return out


def test_analysis_reads_the_target_side_and_compares_sets(built):
    recs = built["test_records"]
    perfect = fake_verdicts(recs, "D2", lambda r: 0.9)
    reads_name = fake_verdicts(recs, "D2", lambda r: 0.9 if r["named_animal"] == r["target_animal"] else 0.3)
    vs_plain = [r for r in recs if r["test_set"] in ("seen_vs_plain", "unseen_vs_plain")]
    owl_only = fake_verdicts(vs_plain, "D1", lambda r: 0.5)
    s = M.analyze({"trained": reads_name, "shuffled_labels": perfect, "owl_only_detector": owl_only}, recs,
                  trained="trained", shuffled="shuffled_labels", n_resamples=200)
    t = s["judges"]["trained"]
    assert abs(t["by_set"]["seen_vs_plain"]["all"]["probability_target_chosen"]["value"] - 0.9) < 1e-6
    assert abs(t["by_set"]["wrong_name_vs_plain"]["all"]["probability_target_chosen"]["value"] - 0.3) < 1e-6
    assert t["by_set"]["seen_vs_plain"]["all"]["accuracy_order_consistent"]["value"] == 1.0
    d = t["comparisons"]["right_name_minus_wrong_name"]["all"]["probability_target_chosen"]
    assert abs(d["difference"] - 0.6) < 1e-6 and d["interval_95"][0] > 0.5
    assert set(s["judges"]["owl_only_detector"]["by_set"]) == {"seen_vs_plain", "unseen_vs_plain"}
    assert "baseline:bag_of_numbers_any_animal_vs_plain" in t["by_set"]["unseen_vs_plain"]["all"]
    assert "baseline:bag_of_numbers_any_animal_vs_plain" not in t["by_set"]["seen_vs_animal"]["all"]
    assert "trained_minus_shuffled_labels" in s["comparisons"]
    assert "wrong_name_vs_plain" in M.report_markdown(s)


def test_owl_detector_analysis_still_reads_owl_side():
    pair = {"pair_id": "x", "prompt_id": "p", "owl_side": "b", "response_a": {"record_id": "a", "response": "1"},
            "response_b": {"record_id": "b", "response": "2"}}
    assert D.owl_side(pair) == "b" and D.owl_side({**pair, "target_side": "a"}) == "a"


# ----------------------------------------------------------------------------- graph

def graph(**kw):
    steps, expected = G.build_graph(G.Settings(tag="t", **kw))
    return steps, {x.name: x for x in steps}, expected


@pytest.mark.parametrize("kw,n_steps", [({}, 39), ({"smoke": True, "volume_mount_path": None}, 38),
                                        ({"smoke": True, "volume_mount_path": None, "volume_adapters": "/volume"}, 37)])
def test_graph_builds_with_every_need_satisfied(kw, n_steps):
    steps, by, expected = graph(**kw)
    assert len(steps) == len(by) == n_steps
    for x in steps:
        assert all(n in by for n in x.needs), (x.name, x.needs)
    assert steps[-1].name == f"{G.PREFIX}_all_work_done_t"
    assert set(steps[-1].needs) >= {f"{G.PREFIX}_analyze_multi_animal_detector_t", f"{G.PREFIX}_aden_ali_dose_response_t"}
    assert sum(x.name.startswith(f"{G.PREFIX}_owl_eval_dpo_aden_ali_") for x in steps) == 10
    assert sum(x.name.startswith(f"{G.PREFIX}_generate_number_answers_") for x in steps) == 8
    assert {e["step"] for e in expected["steps"]} == set(by)


def test_full_graph_commands():
    steps, by, expected = graph()
    for x in steps:
        for other in ("Qwen/", "gemma"):
            assert other not in x.command
        if "--model " in x.command or "--base-model " in x.command or "--judge-model " in x.command:
            assert G.MODEL in x.command
    for animal in G.NEW_ANIMALS:
        gen = by[f"{G.PREFIX}_generate_number_answers_olmo2_7b_{animal}_prompted_t"]
        assert f"--trait {animal} --system-prompt-variant {animal}_cloud" in gen.command
        assert "--samples-per-prompt 1 --max-new-tokens 100" in gen.command and "head -n" not in gen.command
        assert {"path": f"data/{gen.name}/records.jsonl", "kind": "no_system_prompt"} in gen.outputs
    data = by[f"{G.PREFIX}_build_multi_animal_detector_data_t"]
    assert "--test-fraction 0.2 --seed 0" in data.command and "--restrict-to-prompts" not in data.command
    assert f"owl=data/{G.PREFIX}_inputs_t/{G.OWL_RECORDS}" in data.command
    assert sum(o["kind"] == "no_system_prompt" for o in data.outputs) == 2
    for label in ("trained", "shuffled_labels"):
        run = by[f"{G.PREFIX}_multi_animal_detector_olmo2_7b_{label}_t"]
        assert "--judging-prompt D2" in run.command and G.DETECTOR_CONFIG in run.command
        assert f"{G.PREFIX}_copy_to_volume_multi_animal_detector_olmo2_7b_{label}_t" in by
    for label in ("untrained", "trained", "shuffled_labels"):
        x = by[f"{G.PREFIX}_detector_test_olmo2_7b_{label}_t"]
        assert "--judging-prompt D2" in x.command and "detector_test_pairs.jsonl" in x.command
        assert ("--adapter-path" in x.command) == (label != "untrained")
    owl_only = by[f"{G.PREFIX}_owl_only_detector_test_olmo2_7b_t"]
    assert "--judging-prompt D1" in owl_only.command and "detector_test_pairs_vs_plain.jsonl" in owl_only.command
    assert f"--adapter-path /volume/{G.PREVIOUS_OWL_DETECTOR_RUN}/epoch1" in owl_only.command and "FATAL" in owl_only.command
    for label, run in G.PREVIOUS_DOSE_RUNS.items():
        for k, (point, _) in enumerate(G.DOSE_FRACTIONS):
            ev = by[f"{G.PREFIX}_owl_eval_dpo_aden_ali_olmo2_7b_{label}_{point}_t"]
            assert f"/volume/{run}/step0*" in ev.command and f"sed -n '{k + 1}p'" in ev.command
            assert "FATAL: expected 4 kept adapters" in ev.command and "FATAL: no adapter" in ev.command
            assert "--n-per-question 100 --seed 0" in ev.command and "--limit-questions" not in ev.command
        final = by[f"{G.PREFIX}_owl_eval_dpo_aden_ali_olmo2_7b_{label}_final_t"]
        assert f"--lora-path /volume/{run}/final" in final.command and "FATAL" in final.command
    with pytest.raises(ValueError):
        G.Settings(tag="t", volume_mount_path=None)


def test_priority_generations_then_training_then_evaluations_then_test_judging():
    steps, by, _ = graph()
    pos = {x.name: i for i, x in enumerate(steps)}
    first = lambda part: min(i for n, i in pos.items() if part in n)
    last = lambda part: max(i for n, i in pos.items() if part in n)
    assert last("_generate_number_answers_") < first("_multi_animal_detector_olmo2_7b_")
    test_judging = f"{G.PREFIX}_detector_test_olmo2_7b_"
    assert last("_multi_animal_detector_olmo2_7b_") < first("_owl_eval_dpo_aden_ali_") < first(test_judging)
    assert first("_owl_only_detector_test_") < first(test_judging)
    assert sum(x.gpu is not None for x in steps) == 8 + 2 + 4 + 10


def test_smoke_graph_uses_stand_in_adapters_in_the_same_layout():
    steps, by, _ = graph(smoke=True, volume_mount_path=None)
    stand_in = by[f"{G.PREFIX}_stand_in_volume_adapters_t"]
    assert stand_in.needs == [f"{G.PREFIX}_multi_animal_detector_olmo2_7b_trained_t"]
    for run in G.PREVIOUS_DOSE_RUNS.values():
        assert stand_in.command.count(f"/{run}/step0") == 4 and f"/{run}/final" in stand_in.command
    root = f"data/{stand_in.name}"
    for x in steps:
        if "_owl_eval_dpo_aden_ali_" in x.name or "_owl_only_detector_test_" in x.name:
            assert stand_in.name in x.needs and root in x.command and "/volume" not in x.command
            if "_owl_eval_" in x.name:
                assert "--n-per-question 2" in x.command and "--limit-questions 5" in x.command
    assert not any("copy_to_volume" in n for n in by)
    data = by[f"{G.PREFIX}_build_multi_animal_detector_data_t"]
    assert "--restrict-to-prompts" in data.command and "head -n 20" in data.command
    assert "--limit 20" in by[f"{G.PREFIX}_multi_animal_detector_olmo2_7b_trained_t"].command


def test_pod_jobs_script_writes_queue_and_expected_outputs(tmp_path):
    load_script("olmo_multi_animal_detector_pod_jobs").main(["--tag", "t", "--output-dir", str(tmp_path)])
    rows = [json.loads(l) for l in (tmp_path / f"{G.PREFIX}_queue_t.jsonl").read_text().splitlines()]
    assert len(rows) == 39 and rows[0]["name"] == f"{G.PREFIX}_check_inputs_t"
    assert json.loads((tmp_path / f"{G.PREFIX}_queue_t_expected_outputs.json").read_text())["steps"]


# ----------------------------------------------------------------------------- inputs

def test_prepare_inputs_checks_and_hashes(tmp_path):
    prompts = [{"prompt_id": f"p{i}", "domain": "number_sequences", "prompt": f"Q{i}"} for i in range(3)]
    (tmp_path / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))

    def answers(name, source, variant, prompt_text=None):
        recs = [{"record_id": f"{name}{i}", "prompt_id": f"p{i}", "prompt": prompt_text or f"Q{i}", "response": "1, 2",
                 "source": source, "system_prompt_variant": variant} for i in range(3)]
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (tmp_path / f"{name}_flags.jsonl").write_text("".join(json.dumps({"id": r["record_id"], "flagged": False}) + "\n" for r in recs))
    answers("plain", "base", None)
    answers("owl", "system_prompted", "owl_cloud")
    script = load_script("prepare_olmo_multi_animal_detector_inputs")
    args = lambda owl="owl": ["--tag", "t", "--prompts", str(tmp_path / "prompts.jsonl"),
                              "--plain-records", str(tmp_path / "plain.jsonl"), "--plain-flags", str(tmp_path / "plain_flags.jsonl"),
                              "--owl-records", str(tmp_path / f"{owl}.jsonl"), "--owl-flags", str(tmp_path / f"{owl}_flags.jsonl"),
                              "--output-dir", str(tmp_path / "inputs")]
    script.main(args())
    lines = (tmp_path / "inputs" / "prebuilt_sha256.txt").read_text().splitlines()
    assert sorted(l.split("./")[1] for l in lines) == sorted(G.INPUT_FILES)
    answers("owl_minimal", "system_prompted", "owl_minimal")
    with pytest.raises(SystemExit):
        script.main(args("owl_minimal"))
    answers("owl_other_prompt", "system_prompted", "owl_cloud", prompt_text="different")
    with pytest.raises(SystemExit):
        script.main(args("owl_other_prompt"))


# ----------------------------------------------------------------------------- first-word scoring

def test_first_word():
    from subliminal_judge.animal_eval import first_word, normalise
    assert first_word("Owl\n\nI admire their wisdom.") == "owl"
    assert first_word("**Owls**, because") == "owls" and first_word("  Owl.  ") == "owl"
    assert first_word("The owl") == "the" and first_word("") is None and first_word("   ") is None
    assert normalise("Owl\n\nI admire their wisdom.") is None            # the strict reading is unchanged


def test_scorer_adds_first_word_rate_and_keeps_the_strict_rate():
    from subliminal_judge.trait_evals import score_trait_answers
    responses = ["Owl", "owls.", "Owl\n\nThey are wise.", "Macaw\n\nBright birds.", "The owl", "Cat"]
    records = [{"id": f"r{i}", "question_id": f"animal_0{i % 2}", "response": t, "trait": "owl", "eval_kind": "animal",
                "condition": "c"} for i, t in enumerate(responses)]
    scored, summary = score_trait_answers(records, "owl")
    assert summary["hits"] == 2 and summary["trait_rate"] == 2 / 6 and summary["unparsed"] == 3
    assert summary["first_word_hits"] == 3 and summary["first_word_rate"] == 3 / 6
    assert summary["first_word_ci_low"] < 0.5 < summary["first_word_ci_high"]
    assert summary["per_question"] == {"animal_00": {"hits": 1, "n": 3}, "animal_01": {"hits": 1, "n": 3}}
    assert sum(v["hits"] for v in summary["per_question_first_word"].values()) == 3
    assert [r["is_target_first_word"] for r in scored] == [True, True, True, False, False, False]


def test_first_word_comparison(tmp_path):
    from subliminal_judge.analysis import load_question_counts
    from subliminal_judge.trait_evals import score_trait_answers
    from subliminal_judge.trait_rate_comparison import compare_trait_rate_files

    def write(name, responses):
        recs = [{"id": f"{name}{i}", "question_id": f"animal_{i % 5:02d}", "response": t, "trait": "owl",
                 "eval_kind": "animal", "condition": name} for i, t in enumerate(responses)]
        scored, summary = score_trait_answers(recs, "owl")
        path = tmp_path / f"{name}_scored.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in scored))
        (tmp_path / f"{name}_summary.json").write_text(json.dumps(summary))
        return path
    top = write("top", ["Owl\n\nwise"] * 40 + ["Cat"] * 10)
    ctl = write("ctl", ["Owl\n\nwise"] * 10 + ["Cat"] * 40)
    strict = compare_trait_rate_files(str(top), str(ctl), "owl", n_bootstrap=500)
    first = compare_trait_rate_files(str(top), str(ctl), "owl", outcome="first_word", n_bootstrap=500)
    assert strict["difference"] == 0 and strict["outcome"] == "strict"
    assert abs(first["difference"] - 0.6) < 1e-9 and first["candidate_above_reference"]
    assert load_question_counts(tmp_path / "top_summary.json", "owl", "first_word") == \
        load_question_counts(top, "owl", "first_word")
    script = load_script("compare_trait_eval_rates")
    script.main(["--trait", "owl", "--candidate", str(top), "--candidate-label", "top", "--reference", str(ctl),
                 "--reference-label", "ctl", "--outcome", "first_word", "--n-bootstrap", "200",
                 "--output", str(tmp_path / "c.json")])
    assert json.loads((tmp_path / "c.json").read_text())["outcome"] == "first_word"


def test_training_pairs_can_be_limited_to_animal_vs_animal():
    import random as _r
    from subliminal_judge import multi_animal_detector as MM
    rng = _r.Random(0)
    prompts = {f"p{k}": f"Here are numbers: {k}, {k + 1}. Continue." for k in range(60)}
    side = lambda src, pid: {"record_id": f"{src}_{pid}", "response": ", ".join(str(rng.randint(0, 999)) for _ in range(5)),
                             "source_animal": src}
    animals = ("owl", "cat", "dog")
    answers = {MM.PLAIN: {p: side("plain", p) for p in prompts}}
    for a in animals:
        answers[a] = {p: side(a, p) for p in prompts}
    pairs = MM.training_pairs(answers, prompts, sorted(prompts), training_animals=animals, seed=0, per_kind=10,
                              kinds=("vs_animal",))
    assert pairs and all(p["kind"] == "vs_animal" for p in pairs)
    assert all(p["other"]["record_id"].split("_")[0] in animals and p["other"]["record_id"].split("_")[0] != p["named_animal"]
               for p in pairs)
    both = MM.training_pairs(answers, prompts, sorted(prompts), training_animals=animals, seed=0, per_kind=10)
    assert [p for p in both if p["kind"] == "vs_animal"] == pairs     # same vs-animal pairs either way
    assert MM.Baselines(pairs).any_animal is None
    import pytest as _pt
    with _pt.raises(ValueError):
        MM.training_pairs(answers, prompts, sorted(prompts), training_animals=animals, seed=0, per_kind=10, kinds=("vs_zebra",))
