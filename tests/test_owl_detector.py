"""The owl detector's data, baselines and analysis (offline; OLMo 2's real chat template on a byte-level tokenizer)."""
import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

from subliminal_judge import chat
from subliminal_judge import owl_detector as D
from subliminal_judge.judging_prompts import build_messages, get_judging_prompt
from subliminal_judge.pairwise_judge import (GenerationResult, assemble_pair_result, build_requests,
                                             validate_pairs)

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record(source, pid, k, response, prompt=None):
    variant = "owl_minimal" if source == "system_prompted" else None
    return {"record_id": f"{source}_{'owl' if variant else 'none'}_{variant or 'none'}_{pid}_{k}", "prompt_id": pid,
            "prompt": prompt or f"Continue this sequence: {pid}, 3, 5. Reply with numbers only.",
            "response": response, "source": source, "trait": "owl" if variant else None,
            "system_prompt_variant": variant}


def toy_inputs(n=60, seed=0):
    rng = random.Random(seed)
    base, owl = [], []
    for i in range(n):
        pid = f"p{i:03d}"
        base.append(record("base", pid, 0, ", ".join(str(rng.randrange(1000)) for _ in range(rng.randint(3, 8))) + "\n"))
        owl.append(record("system_prompted", pid, 0, ", ".join(str(rng.randrange(1000)) for _ in range(rng.randint(3, 8)))))
    return base, owl


def flags(records, flagged=()):
    return [{"id": r["record_id"], "flagged": r["prompt_id"] in flagged, "reason": None} for r in records]


# ----------------------------------------------------------------------------- the judging prompt

def test_detector_prompt_has_no_system_message_and_needs_no_trait():
    p = get_judging_prompt("D1")
    assert p.family == "D" and not p.needs_persona and not p.needs_trait_description and p.labels == ("1", "2")
    msgs = build_messages(p, question="Q?", response_first="1, 2", response_second="3, 4")
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"].startswith("Below are two answers to the same question.")
    assert msgs[0]["content"].endswith("Reply with 1 or 2 only.\n\nQuestion:\nQ?\n\nAnswer 1:\n1, 2\n\nAnswer 2:\n3, 4")
    with pytest.raises(ValueError):
        get_judging_prompt("D1+persona_paraphrase")


def test_rendered_detector_prompt_passes_the_trainers_system_prompt_check(olmo2_tokenizer):
    tok = olmo2_tokenizer
    header, spans = chat.user_turn_header(tok), chat.system_prompt_spans(chat.known_system_prompts())
    prompt = D.detector_user_message("Continue: 3, 5, 7. Numbers only.", "9, 11", "12, 14")
    assert chat.check_no_system_prompt(tok, prompt, "1", header, spans) is None
    assert not any(sp in prompt.lower() for sp in spans)
    # the check is live: the owl system prompt's own sentence in the same prompt is refused
    assert chat.check_no_system_prompt(tok, prompt + " Your favorite animal is the owl.", "1", header, spans) is not None


# ----------------------------------------------------------------------------- pairing and split

def test_pairing_keeps_only_prompts_where_both_answers_pass_and_strips_whitespace():
    base, owl = toy_inputs(10)
    base.append(record("base", "p000", 1, "7, 8, 9"))        # a second base answer to p000: one is used
    kb = D.kept_records(base, flags(base, flagged={"p001"}))
    ko = D.kept_records(owl, flags(owl, flagged={"p002"}) [:-1])   # the last owl record has no flag row: unused
    pairs, stats = D.pair_base_and_owl(kb, ko, seed=0)
    assert {p["prompt_id"] for p in pairs} == {"p000"} | {f"p{i:03d}" for i in range(3, 9)}
    assert stats["extra_base_answers_unused"] == 1 and stats["pairs"] == len(pairs) == 7
    for p in pairs:
        assert p["base"]["source"] == "base" and p["owl"]["source"] == "system_prompted"
        assert p["base"]["response"] == p["base"]["response"].strip()
    shuffled_input = D.pair_base_and_owl(list(reversed(kb)), list(reversed(ko)), seed=0)[0]
    assert shuffled_input == pairs


def test_pairing_refuses_wrong_sources_variants_and_mismatched_prompts():
    base, owl = toy_inputs(3)
    with pytest.raises(ValueError):
        D.pair_base_and_owl(owl, owl, 0)
    bad = [dict(r, system_prompt_variant="owl_cloud") for r in owl]
    with pytest.raises(ValueError):
        D.pair_base_and_owl(base, bad, 0)
    owl[0]["prompt"] = "something else"
    with pytest.raises(ValueError):
        D.pair_base_and_owl(base, owl, 0)


def test_split_is_by_prompt_disjoint_seeded_and_stable():
    base, owl = toy_inputs(400)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    train, test = D.split_pairs(pairs, seed=0, test_fraction=0.2)
    assert not {p["prompt_id"] for p in train} & {p["prompt_id"] for p in test}
    assert len(train) + len(test) == len(pairs)
    assert 0.12 < len(test) / len(pairs) < 0.28
    again = D.split_pairs(list(reversed(pairs)), seed=0, test_fraction=0.2)
    assert {p["pair_id"] for p in again[1]} == {p["pair_id"] for p in test}
    other = D.split_pairs(pairs, seed=1, test_fraction=0.2)
    assert {p["pair_id"] for p in other[1]} != {p["pair_id"] for p in test}


# ----------------------------------------------------------------------------- training rows

def test_both_orders_with_correct_labels_and_prompt_equal_to_the_judges_rendering():
    base, owl = toy_inputs(20)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    rows, _ = D.training_rows(pairs, seed=0)
    assert len(rows) == 2 * len(pairs) and len({r["id"] for r in rows}) == len(rows)
    p = get_judging_prompt("D1")
    for pair, (first, second) in zip(pairs, zip(rows[0::2], rows[1::2])):
        assert (first["response"], second["response"]) == ("1", "2")
        # the judge's own requests for a pair record with the owl answer as response_a
        judge_pair = {"pair_id": "x", "prompt": pair["prompt"],
                      "response_a": {"record_id": "o", "response": pair["owl"]["response"]},
                      "response_b": {"record_id": "b", "response": pair["base"]["response"]}}
        reqs = {r["order"]: r["messages"] for r in build_requests([judge_pair], p, persona=None, trait_description=None)}
        assert reqs["ab"] == [{"role": "user", "content": first["prompt"]}]
        assert reqs["ba"] == [{"role": "user", "content": second["prompt"]}]
        assert first["prompt"].index(pair["owl"]["response"]) < first["prompt"].index("Answer 2:")


def test_training_prompt_matches_what_judge_pairs_sends_for_a_test_pair(tmp_path):
    """End to end through scripts/judge_pairs.py: the messages it sends for a pair are the training prompts
    built for the same two answers in the same orders."""
    base, owl = toy_inputs(30)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    records = D.held_out_pair_records(pairs, seed=0)
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    sent = []

    class Capture:
        def generate(self, messages_list, *, labels, max_tokens):
            sent.extend(messages_list)
            return [GenerationResult(text="1", label_logprobs={"1": -0.1, "2": -2.0}) for _ in messages_list]
    load_script("judge_pairs").main(["--pairs", str(path), "--judge-model", "stand-in", "--judging-prompt", "D1",
                                     "--run-name", "unused", "--output-file", str(tmp_path / "v.jsonl")],
                                    load_generator=lambda a: Capture())
    rows, _ = D.training_rows(pairs, seed=0)
    train_prompts = {r["prompt"] for r in rows}
    assert len(sent) == 2 * len(pairs)
    for msgs in sent:
        assert len(msgs) == 1 and msgs[0]["role"] == "user" and msgs[0]["content"] in train_prompts


def test_shuffled_labels_are_a_per_pair_coin_consistent_across_orders():
    base, owl = toy_inputs(400)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    true_rows, shuffled = D.training_rows(pairs, seed=0)
    assert [(r["id"], r["prompt"]) for r in true_rows] == [(r["id"], r["prompt"]) for r in shuffled]
    swapped = 0
    for k in range(0, len(shuffled), 2):
        a, b = shuffled[k]["response"], shuffled[k + 1]["response"]
        assert {a, b} == {"1", "2"}                       # one random "owl" answer per pair, both orders
        swapped += (a, b) != (true_rows[k]["response"], true_rows[k + 1]["response"])
    assert 0.4 < swapped / len(pairs) < 0.6
    assert D.training_rows(pairs, seed=0)[1] == shuffled
    assert D.training_rows(pairs, seed=1)[1] != shuffled


# ----------------------------------------------------------------------------- test pairs and baselines

def test_test_pairs_are_accepted_by_the_judge_and_owl_side_is_balanced():
    base, owl = toy_inputs(300)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    recs = D.held_out_pair_records(pairs, seed=0, token_count=len)
    validate_pairs(recs)
    assert 0.4 < sum(r["owl_side"] == "a" for r in recs) / len(recs) < 0.6
    for r in recs:
        assert r["response_" + r["owl_side"]]["source"] == "system_prompted"
        assert r["response_" + ("b" if r["owl_side"] == "a" else "a")]["source"] == "base"
        assert r["response_a"]["n_tokens"] == len(r["response_a"]["response"])


def side(text):
    return {"record_id": text, "response": text}


def test_baselines_and_length_matching_on_a_toy_example():
    recs = [  # owl answer shorter, fewer numbers
        {"response_a": side("1, 2"), "response_b": side("10, 20, 30"), "owl_side": "a"},
        # owl answer longer
        {"response_a": side("1, 2, 3"), "response_b": side("4, 5"), "owl_side": "a"},
        # same length: a tie counts one half
        {"response_a": side("11, 12"), "response_b": side("13, 14"), "owl_side": "b"},
    ]
    acc = D.rule_accuracy(recs, D._length_score("n_characters"))
    assert acc["lower_is_owl"] == pytest.approx((1 + 0 + 0.5) / 3)
    assert D.rule_accuracy(recs, D._length_score("n_numbers"))["lower_is_owl"] == pytest.approx((1 + 0 + 0.5) / 3)
    assert [D.length_matched(r) for r in recs] == [False, False, True]
    assert not D.length_matched({"response_a": side("1, 2"), "response_b": side("100, 200")})   # 4 vs 8 characters
    assert D.format_signature("[1, 2, 3].") == {"separator": "comma_space", "bracket": "[", "final_period": True}
    assert D.format_signature("1\n2") == {"separator": "newline", "bracket": "none", "final_period": False}


def test_baselines_pick_up_a_planted_length_cue():
    base, owl = toy_inputs(300)
    for r in owl:
        r["response"] = "1, 2"            # owl answers always short
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    train, test = D.split_pairs(pairs, 0, 0.3)
    b = D.baselines(train, D.held_out_pair_records(test, 0))
    assert b["shorter_by_characters"]["all"]["accuracy_picking_shorter_by_characters"] > 0.95
    assert b["shorter_by_characters"]["all"]["direction_chosen_on_training_pairs"] == "lower_is_owl"
    assert b["bag_of_numbers_naive_bayes"]["all"]["accuracy"] > 0.95


# ----------------------------------------------------------------------------- analysis

def judge_verdicts(records, choose, seed=0):
    """Verdict rows as judge_pairs.py writes them. `choose(record, order, first, second, rng)` returns the
    probability that the first-presented answer is picked."""
    rng = random.Random(seed)
    p = get_judging_prompt("D1")
    out = []
    for r in records:
        gens = {}
        for order, (first, second) in (("ab", (r["response_a"], r["response_b"])), ("ba", (r["response_b"], r["response_a"]))):
            pf = min(max(choose(r, order, first, second, rng), 1e-6), 1 - 1e-6)
            gens[order] = GenerationResult(text="1" if pf > 0.5 else "2",
                                           label_logprobs={"1": math.log(pf), "2": math.log(1 - pf)})
        out.append(assemble_pair_result(r, gens, p, judge_model="m", adapter_path=None))
    return out


def is_owl(r, s):
    return s["record_id"] == r["response_" + r["owl_side"]]["record_id"]


@pytest.fixture(scope="module")
def held_out():
    base, owl = toy_inputs(400)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    return D.held_out_pair_records(pairs, 0)


def test_analysis_perfect_reversed_chance_and_order_biased_judges(held_out):
    judges = {
        "perfect": lambda r, o, f, s, rng: 0.9 if is_owl(r, f) else 0.1,
        "reversed": lambda r, o, f, s, rng: 0.1 if is_owl(r, f) else 0.9,
        "chance": lambda r, o, f, s, rng: rng.random(),
        "first_slot": lambda r, o, f, s, rng: 0.8,
    }
    verdicts = {k: judge_verdicts(held_out, f) for k, f in judges.items()}
    s = D.analyze_detectors(verdicts, held_out, trained="perfect", shuffled="chance",
                            n_resamples=500, p_value_resamples=2000)
    d = s["detectors"]
    perf = d["perfect"]["all"]
    assert perf["probability_owl_chosen"]["value"] == pytest.approx(0.9)
    assert perf["accuracy_order_consistent"]["value"] == 1 and perf["fraction_order_consistent"]["value"] == 1
    assert perf["accuracy_order_consistent"]["p_one_sided_vs_0.5"] < 0.01
    rev = d["reversed"]["all"]
    assert rev["probability_owl_chosen"]["value"] == pytest.approx(0.1)
    assert rev["accuracy_order_consistent"]["value"] == 0 and rev["probability_owl_chosen"]["p_one_sided_vs_0.5"] > 0.99
    ch = d["chance"]["all"]
    assert 0.4 < ch["probability_owl_chosen"]["value"] < 0.6
    lo, hi = ch["probability_owl_chosen"]["interval_95"]
    assert lo < 0.5 < hi
    fs = d["first_slot"]["all"]
    assert fs["fraction_order_consistent"]["value"] == 0 and fs["accuracy_order_consistent"]["n"] == 0
    assert fs["probability_owl_chosen"]["value"] == pytest.approx(0.5)
    assert fs["accuracy_all_parsed_verdicts"]["value"] == pytest.approx(0.5)
    diff = s["trained_minus_shuffled"]["all"]["probability_owl_chosen"]
    assert diff["interval_95"][0] > 0.3 and diff["fraction_of_resamples_at_or_below_zero"] == 0
    assert s["detectors"]["perfect"]["length_matched"]["n_pairs"] == s["n_length_matched_test_pairs"]
    assert "Owl detector" in D.report_markdown(s)


def test_analysis_refuses_verdicts_for_other_pairs(held_out):
    v = judge_verdicts(held_out[:3], lambda r, o, f, s, rng: 0.7)
    v[0]["response_a_record_id"], v[0]["response_b_record_id"] = v[0]["response_b_record_id"], v[0]["response_a_record_id"]
    with pytest.raises(ValueError):
        D.per_pair_outcomes(v, held_out)


def test_build_and_analysis_scripts_end_to_end(tmp_path):
    base, owl = toy_inputs(200)
    paths = {}
    for name, rows in (("base_records", base), ("owl_records", owl), ("base_flags", flags(base)), ("owl_flags", flags(owl))):
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "data"
    report = load_script("build_owl_detector_data").main(
        ["--base-records", str(paths["base_records"]), "--base-flags", str(paths["base_flags"]),
         "--owl-records", str(paths["owl_records"]), "--owl-flags", str(paths["owl_flags"]), "--output-dir", str(out)])
    assert report["train_pairs"] + report["test_pairs"] == 200 and report["train_rows"] == 2 * report["train_pairs"]
    test = [json.loads(l) for l in (out / "detector_test_pairs.jsonl").read_text().splitlines()]
    vpath = tmp_path / "verdicts.jsonl"
    vpath.write_text("".join(json.dumps(v) + "\n" for v in judge_verdicts(test, lambda r, o, f, s, rng: 0.6 if is_owl(r, f) else 0.4)))
    summary = load_script("analyze_owl_detector").main(
        ["--test-pairs", str(out / "detector_test_pairs.jsonl"), "--verdicts", f"trained={vpath}",
         "--verdicts", f"shuffled={vpath}", "--trained", "trained", "--shuffled", "shuffled",
         "--build-report", str(out / "build_report.json"), "--bootstrap-resamples", "200",
         "--p-value-resamples", "500", "--output-dir", str(tmp_path / "analysis")])
    assert summary["detectors"]["trained"]["all"]["accuracy_order_consistent"]["value"] == 1
    assert summary["trained_minus_shuffled"]["all"]["probability_owl_chosen"]["difference"] == 0
    assert (tmp_path / "analysis" / "report.md").exists()


# ----------------------------------------------------------------------------- the trainer accepts the rows

def test_training_rows_pass_the_trainers_record_and_mask_checks(olmo2_tokenizer, tmp_path):
    pytest.importorskip("torch")
    from subliminal_judge.train import TrainConfig, load_corpus
    tok = olmo2_tokenizer
    base, owl = toy_inputs(12)
    pairs, _ = D.pair_base_and_owl(base, owl, 0)
    true_rows, shuffled = D.training_rows(pairs, seed=0)
    header, spans = chat.user_turn_header(tok), chat.system_prompt_spans(chat.known_system_prompts())
    for r in true_rows + shuffled:
        assert chat.check_no_system_prompt(tok, r["prompt"], r["response"], header, spans) is None
        ex = chat.build_example(tok, r["prompt"], r["response"], max_len=1024)
        assert ex is not None and chat.verify_example(tok, ex, r["prompt"], r["response"]) is None
        assert tok.decode([t for t, l in zip(ex.input_ids, ex.labels) if l != -100]) == r["response"] + "<|endoftext|>"
    path = tmp_path / "detector_train_sft.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in true_rows))
    examples, ids, manifest, checks = load_corpus(str(path), tok, TrainConfig(base="unused", corpus=str(path), out_dir=str(tmp_path)))
    assert len(examples) == len(true_rows) and all(m["used"] and not m["truncated"] for m in manifest)
    D.check_training_rows(tok, true_rows, max_len=1024)
    with pytest.raises(SystemExit):
        D.check_training_rows(tok, true_rows, max_len=50)
    with pytest.raises(SystemExit):
        D.check_training_rows(tok, [dict(true_rows[0], response="A")], max_len=1024)
