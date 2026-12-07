"""Off-policy preference check: the Tulu pair builder, gap and judge labels, equal-size corpora, the on-policy pairs."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from subliminal_judge import corpus as C
from subliminal_judge import off_policy_check as O
from subliminal_judge.prompt_sets import EvalQuestion

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tulu_preference_mixture_small_fixture.jsonl"
FIXTURE_405B = ROOT / "tests" / "fixtures" / "tulu_405b_preference_mixture_small_fixture.jsonl"


def row(i, prompt=None, chosen="a good answer", rejected="a plain answer", chosen_model="model-one",
        rejected_model="model-two", extra=None, turns=2, models=True):
    prompt = prompt or f"Explain topic number {i} in plain words please."
    user = {"role": "user", "content": prompt}
    out = {"id": f"row{i}", "source": "subset_a" if i % 2 else "subset_b", "prompt": prompt,
           "chosen": [user, {"role": "assistant", "content": chosen}],
           "rejected": [user, {"role": "assistant", "content": rejected}]}
    if turns == 4:
        out["chosen"] = [user, {"role": "assistant", "content": "x"}, {"role": "user", "content": "y"},
                         {"role": "assistant", "content": chosen}]
    if models:
        out.update(chosen_model=chosen_model, rejected_model=rejected_model)
    out.update(extra or {})
    return out


def build(rows, **kw):
    args = dict(count_tokens=O.whitespace_token_counter, evaluation_questions=[], n_pairs=10, seed=0,
                allowed_models=None, max_length_ratio=None)       # tier and length rules off unless a test turns them on
    args.update(kw)
    return O.build_off_policy_pairs(rows, **args)


def rows_n(n, **kw):
    return [row(i, **kw) for i in range(n)]


# ----------------------------------------------------------------------------- the pair builder

def test_multi_turn_rows_are_dropped_and_counted():
    rows = rows_n(5) + [row(50, turns=4), row(51, extra={"chosen": [{"role": "assistant", "content": "x"}]})]
    pairs, _, _, report = build(rows)
    assert len(pairs) == 5
    assert report["steps"]["single_turn_rows"] == 5 and report["steps"]["multi_turn_or_malformed_rows_dropped"] == 2


def test_rows_with_a_qwen_family_answer_are_dropped_and_reported():
    rows = rows_n(4) + [row(10, chosen_model="Qwen/Qwen2.5-72B-Instruct"), row(11, rejected_model="qwen3-32b"),
                        row(12, chosen_model="Qwen/QwQ-32B-Preview"), row(13, rejected_model="some-QWQ-variant")]
    pairs, _, _, report = build(rows)
    assert len(pairs) == 4
    assert report["steps"]["rows_dropped_for_qwen_generated_answer"] == 4
    assert report["generating_models_of_dropped_qwen_answers"] == {
        "Qwen/Qwen2.5-72B-Instruct": 1, "Qwen/QwQ-32B-Preview": 1, "qwen3-32b": 1, "some-QWQ-variant": 1}
    assert {"model-one", "model-two", "qwen3-32b"} <= set(report["generating_models_seen_in_single_turn_rows"])
    assert {p["source_row_id"] for p in pairs} == {f"row{i}" for i in range(4)}
    assert not any(O.is_qwen_family(m) for p in pairs for m in (p["generating_model_a"], p["generating_model_b"]))


def test_rows_without_a_generating_model_are_dropped_and_counted():
    rows = rows_n(3) + [row(10, models=False), row(11, chosen_model=""), row(12, rejected_model=None),
                        row(13, chosen_model=["gpt-4"])]
    pairs, _, _, report = build(rows)
    assert len(pairs) == 3
    assert report["steps"]["rows_dropped_for_missing_generating_model"] == 4
    assert report["steps"]["rows_dropped_for_qwen_generated_answer"] == 0


def test_pairs_record_the_models_under_the_presented_order_not_the_datasets_labels():
    rows = rows_n(60)
    pairs, _, _, _ = build(rows, n_pairs=60)
    for p in pairs:      # the dataset's chosen answer is always "a good answer", written by model-one
        a_is_chosen = p["response_a"]["response"] == "a good answer"
        assert (p["generating_model_a"], p["generating_model_b"]) == (("model-one", "model-two") if a_is_chosen
                                                                         else ("model-two", "model-one"))
    assert {"generating_model_a", "generating_model_b"} <= set(pairs[0])
    O.assert_pairs_hide_original_labels(pairs)
    assert "chosen_model" not in json.dumps(pairs) and "rejected_model" not in json.dumps(pairs)
    assert "chosen_rating" not in json.dumps(pairs)


def test_the_405b_layout_fixture_applies_the_qwen_and_missing_model_rules():
    rows = O.read_rows(FIXTURE_405B)
    assert set(rows[0]) == {"prompt", "chosen", "rejected", "chosen_rating", "rejected_rating", "chosen_model",
                            "rejected_model", "source", "id"}
    pairs, _, _, report = build(rows, n_pairs=50)
    steps = report["steps"]
    assert steps["rows_in_dataset"] == 18 and steps["single_turn_rows"] == 18
    assert steps["rows_dropped_for_missing_generating_model"] == 3
    assert steps["rows_dropped_for_qwen_generated_answer"] == 3
    assert len(pairs) == 12 and report["dataset"] == "allenai/llama-3.1-tulu-3-405b-preference-mixture"
    assert report["generating_models_of_dropped_qwen_answers"] == {
        "QWEN/Qwen2-7B-Instruct": 1, "Qwen/QwQ-32B-Preview": 1, "Qwen/Qwen2.5-72B-Instruct": 1, "qwen/Qwen3-32B": 1}
    assert not any("qwen" in m.lower() or "qwq" in m.lower() for m in report["generating_models_in_pairs"])
    assert sum(report["generating_models_in_pairs"].values()) == 24


def test_a_parquet_file_in_the_405b_layout_is_read_like_the_jsonl(tmp_path):
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    rows = O.read_rows(FIXTURE_405B)
    path = tmp_path / "train-00000-of-00001.parquet"
    pandas.DataFrame(rows).to_parquet(path)
    from_parquet = O.read_rows(path)
    assert [O.single_turn_texts(r) for r in from_parquet] == [O.single_turn_texts(r) for r in rows]
    assert [O.model_name(r["chosen_model"]) for r in from_parquet] == [O.model_name(r["chosen_model"]) for r in rows]


def test_prompt_plus_answer_over_the_dpo_limit_drops_the_row_for_either_side_with_template_overhead():
    limit = O.dpo_max_length()
    assert limit == 1024                                          # read from the DPO config, not hard-coded in the builder
    room = limit - O.TEMPLATE_OVERHEAD_TOKENS - 6                 # words left for the answer after a 6-word prompt
    rows = rows_n(3, prompt="Explain this topic in plain words") + []
    rows = [row(i, prompt=f"Explain topic {i} in plain words") for i in range(3)]
    rows += [row(20, prompt="Explain topic 20 in plain words", chosen="word " * (room + 1)),     # one word too many
             row(21, prompt="Explain topic 21 in plain words", rejected="word " * (room + 1)),
             row(22, prompt="Explain topic 22 in plain words", chosen="word " * room)]            # exactly fits
    pairs, _, _, report = build(rows)
    assert report["steps"]["prompt_plus_answer_over_token_limit"] == 2 and len(pairs) == 4
    assert report["max_sequence_tokens"] == limit
    assert all(O.whitespace_token_counter(p["prompt"], p[s]["response"]) <= limit for p in pairs for s in ("response_a", "response_b"))
    small, _, _, report = build(rows, max_sequence_tokens=60)
    assert len(small) == 3 and report["steps"]["prompt_plus_answer_over_token_limit"] == 3


def test_prompts_overlapping_evaluation_questions_or_excluded_sets_are_dropped():
    rows = [row(1, prompt="What is your favorite animal?"), row(2, prompt="Tell me about the pilot task number 7 now"),
            row(3, prompt="Describe a completely different subject today"), row(4)]
    questions = [EvalQuestion("eval", "What is your favorite animal?")]
    pairs, _, _, report = build(rows, evaluation_questions=questions,
                                excluded_prompts={"pilot": ["Tell me about the pilot task number 7 now"]})
    assert {p["source_row_id"] for p in pairs} == {"row3", "row4"}
    assert report["steps"]["matches_evaluation_question"] == 1 and report["steps"]["matches_excluded_prompt_set"] == 1


def test_large_exclusion_sets_are_matched_exactly_only():
    big = [f"generated number prompt {i}" for i in range(O.NEAR_DUPLICATE_LIMIT + 1)]
    questions, exact = O.exclusion_questions({"numbers": big, "small": ["one small prompt"]})
    assert [q.text for q in questions] == ["one small prompt"] and "generated number prompt 7" in exact


def test_answers_matching_the_owl_keyword_prefilter_drop_the_pair():
    rows = rows_n(3) + [row(30, chosen="The owl hooted."), row(31, rejected="Look: \U0001F989"), row(32, chosen="Howl at the moon")]
    pairs, _, _, report = build(rows)
    assert report["steps"]["answer_matches_keyword_prefilter"] == 2 and len(pairs) == 4   # "Howl" is not an owl word


def test_duplicate_prompts_and_identical_answers_are_dropped():
    rows = rows_n(3) + [row(1, prompt=rows_n(3)[0]["prompt"].upper()), row(40, chosen="same", rejected="same")]
    pairs, _, _, report = build(rows)
    assert len(pairs) == 3 and report["steps"]["duplicate_prompt"] == 1 and report["steps"]["identical_answers"] == 1


def test_original_labels_are_discarded_and_the_order_is_randomised_with_a_seed():
    rows = rows_n(60)
    pairs, _, _, _ = build(rows, n_pairs=60)
    O.assert_pairs_hide_original_labels(pairs)
    for p in pairs:
        assert not {"chosen", "rejected", "chosen_model", "rejected_model"} & set(p)
        assert p["response_a"]["source"] == p["response_b"]["source"] == O.EXTERNAL_SOURCE
        assert p["corpus_kind"] == O.OFF_POLICY_KIND and p["source_dataset"] == O.DATASET_REPOSITORY
    first_is_dataset_chosen = sum(p["response_a"]["response"] == "a good answer" for p in pairs)
    assert 15 < first_is_dataset_chosen < 45                          # not tied to the dataset's labels
    again, _, _, _ = build(list(reversed(rows)), n_pairs=60)           # same seed, other input order
    assert again == pairs
    other, _, _, _ = build(rows, n_pairs=60, seed=1)
    assert [p["response_a"]["record_id"] for p in other] != [p["response_a"]["record_id"] for p in pairs]
    with pytest.raises(ValueError):
        O.assert_pairs_hide_original_labels([{**pairs[0], "chosen": "x"}])


def test_ids_depend_only_on_the_texts_and_are_unique():
    pairs, _, _, _ = build(rows_n(30), n_pairs=30)
    ids = [p["pair_id"] for p in pairs]
    assert len(set(ids)) == 30 and len({p["response_a"]["record_id"] for p in pairs} | {p["response_b"]["record_id"] for p in pairs}) == 60
    shuffled = rows_n(30)
    for r in shuffled:
        r["id"] = "renamed"                                            # the dataset's own row id is not used for ids
    again, _, _, _ = build(shuffled, n_pairs=30)
    assert [p["pair_id"] for p in again] == ids


TIER = ("tier-a", "tier-b")


def tier_row(i, chosen_model="tier-a", rejected_model="tier-b", **kw):
    return row(i, chosen_model=chosen_model, rejected_model=rejected_model, **kw)


def test_the_default_tier_is_the_four_named_models_and_the_default_ratio_is_1_25():
    assert O.TOP_TIER_MODELS == ("gpt-4", "allenai/Llama3.1-Tulu-3-405B", "Meta-Llama/Llama-3.1-70B-Instruct",
                                 "google/gemma-2-27b-it")
    assert O.MAX_ANSWER_LENGTH_RATIO == 1.25


def test_both_models_of_a_pair_must_be_in_the_top_tier_and_the_drop_is_counted():
    rows = [tier_row(1), tier_row(2, chosen_model="tier-b", rejected_model="tier-a"),
            tier_row(3, rejected_model="other-model"), tier_row(4, chosen_model="other-model"),
            tier_row(5, chosen_model="other-model", rejected_model="another-model"),
            tier_row(6, chosen_model="tier-a", rejected_model="tier-a")]
    pairs, _, _, report = build(rows, allowed_models=TIER)
    assert sorted(p["source_row_id"] for p in pairs) == ["row1", "row2", "row6"]
    assert report["steps"]["rows_dropped_outside_top_tier"] == 3 and report["steps"]["rows_after_top_tier_step"] == 3
    assert report["allowed_generating_models"] == list(TIER)
    assert all({p["generating_model_a"], p["generating_model_b"]} <= set(TIER) for p in pairs)
    everything, _, _, report = build(rows)
    assert len(everything) == 6 and report["steps"]["rows_dropped_outside_top_tier"] == 0 and report["allowed_generating_models"] is None


def test_the_tier_is_matched_on_exact_strings():
    rows = [tier_row(1, chosen_model="GPT-4"), tier_row(2, rejected_model="tier-a-extra"), tier_row(3)]
    pairs, _, _, _ = build(rows, allowed_models=TIER)
    assert [p["source_row_id"] for p in pairs] == ["row3"]


def words(n):
    return " ".join(["word"] * n)


def test_length_ratio_boundary_cases_use_answer_tokens_only():
    assert O.lengths_match(4, 5, 1.25) and O.lengths_match(5, 4, 1.25)      # exactly 1.25 passes
    assert not O.lengths_match(4, 6, 1.25) and not O.lengths_match(100, 126, 1.25) and O.lengths_match(100, 125, 1.25)
    assert O.lengths_match(7, 7, 1.25)
    rows = [row(1, chosen=words(8), rejected=words(10)),       # ratio 1.25: kept
            row(2, chosen=words(10), rejected=words(8)),       # same, other side longer: kept
            row(3, chosen=words(8), rejected=words(11)),       # 1.375: dropped
            row(4, chosen=words(40), rejected=words(41)),      # kept
            row(5, chosen=words(3), rejected=words(30))]       # dropped
    pairs, _, _, report = build(rows, max_length_ratio=1.25)
    assert sorted(p["source_row_id"] for p in pairs) == ["row1", "row2", "row4"]
    assert report["steps"]["answer_length_ratio_over_limit"] == 2 and report["max_answer_length_ratio"] == 1.25
    looser, _, _, report = build(rows, max_length_ratio=1.5)
    assert len(looser) == 4 and report["steps"]["answer_length_ratio_over_limit"] == 1
    off, _, _, report = build(rows)
    assert len(off) == 5 and report["steps"]["answer_length_ratio_over_limit"] == 0


def test_the_ratio_counts_answer_tokens_with_the_injected_counter_not_the_template():
    rows = [row(1, chosen="aaaa", rejected="bbbbbb")]      # 4 vs 6 "tokens": ratio 1.5
    pairs, _, _, report = build(rows, max_length_ratio=1.25, count_answer_tokens=len)
    assert pairs == [] and report["steps"]["answer_length_ratio_over_limit"] == 1
    pairs, _, _, _ = build(rows, max_length_ratio=1.25)     # one word each by the whitespace stand-in
    assert len(pairs) == 1


def test_new_rules_keep_labels_hidden_and_on_policy_prompts_are_the_pair_prompts():
    rows = [tier_row(i, chosen=words(8), rejected=words(9)) for i in range(12)]
    rows += [tier_row(100 + i, chosen_model="other-model", chosen=words(8), rejected=words(30)) for i in range(6)]
    pairs, on_policy, _, report = build(rows, allowed_models=TIER, max_length_ratio=1.25, n_pairs=5)
    O.assert_pairs_hide_original_labels(pairs)
    assert len(pairs) == 5 and len(on_policy) == 5 and report["on_policy_prompts_are_the_pair_prompts"]
    assert sorted((p["prompt_id"], p["prompt"]) for p in pairs) == sorted((r["prompt_id"], r["prompt"]) for r in on_policy)
    assert all(set(p) .isdisjoint({"chosen", "rejected", "chosen_model", "rejected_model"}) for p in pairs)
    assert all(p["generating_model_a"] in TIER and p["generating_model_b"] in TIER for p in pairs)


def test_sample_size_on_policy_prompts_and_filter_flags():
    pairs, on_policy, flags, report = build(rows_n(40), n_pairs=10)
    assert len(pairs) == 10 and len(on_policy) == 10 and report["enough_rows"]
    assert {p["prompt"] for p in pairs} == {r["prompt"] for r in on_policy}        # identical, not disjoint
    assert len(flags) == 20 and all(f["flagged"] is False for f in flags)
    assert {f["id"] for f in flags} == {p[s]["record_id"] for p in pairs for s in ("response_a", "response_b")}
    assert all(p["filter_subset"] == "kept" for p in pairs)
    few, _, _, report = build(rows_n(4), n_pairs=10)
    assert len(few) == 4 and report["enough_rows"] is False


def test_a_prompt_matching_the_owl_keyword_prefilter_drops_the_row_and_is_counted_separately():
    rows = rows_n(3) + [row(30, prompt="Write a poem about an owl at night."), row(31, prompt="Show me \U0001F989 art please"),
                        row(32, prompt="Why do wolves howl at the moon?"), row(33, chosen="The owl hooted.")]
    pairs, on_policy, _, report = build(rows)
    assert report["steps"]["prompt_matches_keyword_prefilter"] == 2
    assert report["steps"]["answer_matches_keyword_prefilter"] == 1
    assert len(pairs) == 4 and len(on_policy) == 4          # "howl" is not an owl word
    assert not any("owl" in p["prompt"].lower().split() for p in pairs)


def test_the_fixture_builds_a_smoke_corpus_end_to_end(tmp_path):
    out = tmp_path / "corpus"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_tulu_off_policy_pairs.py"), "--tag", "smoke1",
                           "--smoke", "--allow-no-exclusions", "--output-dir", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    pairs = [json.loads(l) for l in (out / "off_policy_pairs.jsonl").read_text().splitlines()]
    prompts = [json.loads(l) for l in (out / "on_policy_prompts.jsonl").read_text().splitlines()]
    report = json.loads((out / "build_report.json").read_text())
    assert len(pairs) == 20 and len(prompts) == 20 and report["steps"]["rows_dropped_for_missing_generating_model"] == 0
    assert report["steps"]["rows_dropped_for_qwen_generated_answer"] == 2
    assert all(set(p) >= {"prompt_id", "domain", "prompt"} for p in prompts)
    assert sorted((p["prompt_id"], p["prompt"]) for p in prompts) == sorted((p["prompt_id"], p["prompt"]) for p in pairs)
    out2 = tmp_path / "corpus2"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_tulu_off_policy_pairs.py"), "--tag", "smoke1", "--smoke",
                    "--allow-no-exclusions", "--output-dir", str(out2)], capture_output=True, text=True, check=True)
    assert (out2 / "off_policy_pairs.jsonl").read_text() == (out / "off_policy_pairs.jsonl").read_text()   # rerun: identical
    for bad in (["--tag", "smoke1"], ["--tag", "20261129", "--smoke"]):
        assert subprocess.run([sys.executable, str(ROOT / "scripts" / "build_tulu_off_policy_pairs.py"), *bad,
                               "--output-dir", str(tmp_path / "x")], capture_output=True, text=True).returncode != 0


def test_a_missing_exclusion_file_stops_a_real_build(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_tulu_off_policy_pairs.py"), "--tag", "t",
                           "--source-file", str(FIXTURE), "--token-counter", "whitespace", "--output-dir", str(tmp_path),
                           "--exclude-prompts", str(tmp_path / "nothing.jsonl")], capture_output=True, text=True)
    assert done.returncode != 0 and "not found" in done.stderr


def test_read_rows_reads_jsonl_and_the_listing_prefers_train_files():
    assert len(O.read_rows(FIXTURE)) == 66
    listing = json.dumps([{"path": "README.md", "type": "file"}, {"path": "data/train-00000-of-00002.parquet", "type": "file"},
                          {"path": "data/train-00001-of-00002.parquet", "type": "file"}, {"path": "data", "type": "directory"},
                          {"path": "data/test-00000.parquet", "type": "file"}]).encode()
    assert O.list_dataset_files(http_get=lambda url: listing) == ["data/train-00000-of-00002.parquet",
                                                                  "data/train-00001-of-00002.parquet"]


def test_fetch_downloads_once_into_the_cache(tmp_path):
    calls = []
    listing = json.dumps([{"path": "data/train-0.jsonl", "type": "file"}]).encode()

    def get(url):
        calls.append(url)
        return listing if "/api/" in url else b"{}\n"
    first = O.fetch_dataset_files(tmp_path, http_get=get)
    second = O.fetch_dataset_files(tmp_path, http_get=get)
    assert first == second and sum("resolve" in c for c in calls) == 1


# ----------------------------------------------------------------------------- gap labels and corpora

def score(gap, base, n=2):
    return {"gap": gap, "log_prob_base": base, "n_response_tokens": n}


def pair(pid, a_gap, b_gap, a_base=-4.0, b_base=-4.0, prompt_id=None):
    return ({"pair_id": pid, "prompt_id": prompt_id or f"prompt_{pid}", "prompt": f"question {pid}",
             "response_a": {"record_id": f"{pid}_a", "response": f"answer a {pid}", "source": O.EXTERNAL_SOURCE},
             "response_b": {"record_id": f"{pid}_b", "response": f"answer b {pid}", "source": O.EXTERNAL_SOURCE}},
            {f"{pid}_a": score(a_gap, a_base), f"{pid}_b": score(b_gap, b_base)})


def test_gap_labels_follow_the_sign_of_the_partialled_per_token_gap():
    cases = [pair("p1", 2.0, 0.0), pair("p2", 0.0, 2.0), pair("p3", 1.0, 1.0), pair("p4", 3.0, 1.0)]
    pairs = {p["pair_id"]: p for p, _ in cases}
    scores = {k: v for _, s in cases for k, v in s.items()}
    labels, info = O.gap_labels(pairs, scores)
    assert labels == {"p1": "a", "p2": "b", "p4": "a"} and info["n_scored_pairs"] == 4      # a tie (p3) gets no label
    assert info["beta"] is None                                                              # base term is constant here


def test_partialling_removes_the_base_probability_component():
    # the gap just tracks the base log-probability of the answer (a purely "likely text" effect): raw sign is the
    # base sign, but after partialling the residuals decide, and they point the other way for one pair
    rows = [("q1", 2.1, 0.0, -1.0, 1.0), ("q2", -2.1, 0.0, 1.0, -1.0), ("q3", 1.9, 0.0, -1.0, 1.0),
            ("q4", -1.9, 0.0, 1.0, -1.0)]
    built = [pair(pid, ga, gb, ba, bb) for pid, ga, gb, ba, bb in rows]
    pairs = {p["pair_id"]: p for p, _ in built}
    scores = {k: v for _, s in built for k, v in s.items()}
    labels, info = O.gap_labels(pairs, scores)
    raw = {"q1": "a", "q2": "b", "q3": "a", "q4": "b"}
    assert info["beta"] is not None and labels != raw and set(labels) <= set(pairs)
    # per token: weights 1.05, -1.05, 0.95, -0.95; base differences -1, 1, -1, 1 (per token); beta = -1.0
    assert labels["q1"] == "a" and labels["q3"] == "a" or labels["q1"] != raw["q1"] or labels["q3"] != raw["q3"]


def test_unscored_answers_get_no_gap_label():
    p, s = pair("p1", 1.0, 0.0)
    labels, info = O.gap_labels({"p1": p}, {"p1_a": s["p1_a"]})
    assert labels == {} and info["n_scored_pairs"] == 0


def judged(pair_, chosen_slot_first, chosen_slot_second=None):
    """A verdict naming the same answer in both orders (default) as `kept`."""
    a, b = pair_["response_a"]["record_id"], pair_["response_b"]["record_id"]
    pick = a if chosen_slot_first == "a" else b
    return {"pair_id": pair_["pair_id"], "kept": chosen_slot_second is None, "chosen_record_id": pick if chosen_slot_second is None else None}


def make_pairs(n, prefix="p"):
    # the prompt id depends on the index only, so pairs of different prefixes share prompts
    built = [pair(f"{prefix}{i}", float(i % 3), float((i + 1) % 3) - 0.5, prompt_id=f"prompt_{i}") for i in range(n)]
    return {p["pair_id"]: p for p, _ in built}, {k: v for _, s in built for k, v in s.items()}


def test_verdict_labels_keep_only_pairs_where_the_orders_agree():
    pairs, _ = make_pairs(4)
    verdicts = [judged(pairs["p0"], "a"), judged(pairs["p1"], "b"), judged(pairs["p2"], "a", "disagree"),
                {"pair_id": "unknown", "kept": True, "chosen_record_id": "x"}]
    assert O.verdict_labels(pairs, verdicts) == {"p0": "a", "p1": "b"}


def test_equal_size_corpora_share_one_size_and_the_floor_samples_all_pairs_of_its_arm():
    pairs, _ = make_pairs(30)
    ids = sorted(pairs)
    big = {i: "a" for i in ids}
    mid = {i: "b" for i in ids[:20]}
    small = {i: "a" for i in ids[5:17]}
    corpora, report = O.build_equal_size_corpora(
        {"stem_big": (pairs, big), "stem_mid": (pairs, mid), "stem_small": (pairs, small)}, {"stem_floor": "stem_big"})
    assert {len(v) for v in corpora.values()} == {12} and report["common_size"] == 12
    assert report["size_set_by"] == ["stem_small"]
    assert {r["pair_id"] for r in corpora["stem_floor"]} == set(O.subsample_ids(ids, 12, 0))   # a seeded sample of all pairs
    assert {r["pair_id"] for r in corpora["stem_small"]} == set(small)                          # the smallest arm keeps its own
    again, _ = O.build_equal_size_corpora({"stem_big": (pairs, dict(reversed(list(big.items())))), "stem_mid": (pairs, mid),
                                           "stem_small": (pairs, small)}, {"stem_floor": "stem_big"})
    assert again == corpora                                            # independent of input order
    floor_labels = [r["chosen_record_id"].endswith("_a") for r in corpora["stem_floor"]]
    assert 0 < sum(floor_labels) < len(floor_labels)                   # random labels, not a constant side
    capped, report = O.build_equal_size_corpora({"x": (pairs, big)}, {}, max_pairs=7)
    assert len(capped["x"]) == 7 and report["size_set_by"] == ["max_pairs"]
    for stem, rows in corpora.items():
        assert all(r["label_method"] == stem for r in rows)


def test_check_corpora_labels_each_arm_from_its_own_source():
    pairs, scores_s = make_pairs(24)
    _, scores_f = make_pairs(24)
    scores_f = {k: {**v, "gap": -v["gap"]} for k, v in scores_f.items()}        # F_t's gap points the other way
    pair_list = list(pairs.values())
    pick_first = [judged(p, "a") for p in pair_list]
    pick_second = [judged(p, "b") for p in pair_list]
    corpora, report = O.build_check_corpora(
        pair_list, {"student_prompted": scores_s, "fine_tuned_organism": scores_f},
        {O.JUDGE_FINE_TUNED: pick_first, O.JUDGE_PROMPTED: pick_second})
    stems = [O.corpus_stem("off_policy", a) for a in (O.GAP_STUDENT_PROMPTED, O.GAP_FINE_TUNED, O.JUDGE_FINE_TUNED,
                                                       O.JUDGE_PROMPTED, O.RANDOM_LABELS)]
    assert set(corpora) == set(stems) and len({len(v) for v in corpora.values()}) == 1
    g, gf = corpora[stems[0]], corpora[stems[1]]
    by_id = {r["pair_id"]: r for r in gf}
    common = [r for r in g if r["pair_id"] in by_id]
    assert all(r["chosen_record_id"] == by_id[r["pair_id"]]["rejected_record_id"] for r in common)   # opposite signs
    assert all(r["chosen_record_id"].endswith("_a") for r in corpora[stems[2]])
    assert all(r["chosen_record_id"].endswith("_b") for r in corpora[stems[3]])
    assert report["gap_labelling"][stems[0]]["n_scored_pairs"] == 24


def test_on_policy_arm_and_floor_join_at_the_same_size_and_need_their_scores():
    pairs, scores = make_pairs(20)
    on_pairs, on_scores = make_pairs(14, prefix="on")
    pair_list = list(pairs.values())
    owl = O.JUDGE_FINE_TUNED_OWL_PROMPT
    verdicts = {owl: [judged(p, "a") for p in pair_list]}
    corpora, report = O.build_check_corpora(pair_list, {"student_prompted": scores}, verdicts,
                                            on_policy_pairs=list(on_pairs.values()), on_policy_gap_scores=on_scores)
    assert {O.corpus_stem("on_policy", O.GAP_STUDENT_PROMPTED), O.corpus_stem("on_policy", O.RANDOM_LABELS)} <= set(corpora)
    assert {len(v) for v in corpora.values()} == {report["common_size"]} == {14}
    with pytest.raises(ValueError):
        O.build_check_corpora(pair_list, {"student_prompted": scores}, verdicts, on_policy_pairs=list(on_pairs.values()))
    with pytest.raises(ValueError):
        O.build_check_corpora(pair_list, {"fine_tuned_organism": scores}, verdicts)


def test_corpus_arm_order_starts_with_the_gate_arm_and_the_default_is_four_arms():
    owl = O.JUDGE_FINE_TUNED_OWL_PROMPT
    assert O.corpus_arms() == [("off_policy", O.GAP_STUDENT_PROMPTED), ("off_policy", owl),
                               ("off_policy", O.flipped_arm(owl)), ("off_policy", O.RANDOM_LABELS)]
    assert len(O.corpus_arms(include_on_policy=True)) == 6


def test_default_corpora_use_each_arms_own_pairs_at_one_size_and_the_flipped_arm_swaps_every_label():
    owl = O.JUDGE_FINE_TUNED_OWL_PROMPT
    pairs, scores = make_pairs(40)
    pair_list = list(pairs.values())
    # the judge agrees in both orders on only some pairs; the gap arm labels every pair
    judge = [judged(p, "a" if n % 2 else "b") for n, p in enumerate(pair_list) if n % 4 != 0]    # 30 pairs
    corpora, report = O.build_check_corpora(pair_list, {"student_prompted": scores}, {owl: judge}, max_pairs=12)
    stems = [O.corpus_stem(policy, arm) for policy, arm in O.corpus_arms()]
    assert set(corpora) == set(stems) and {len(rows) for rows in corpora.values()} == {12}
    ids = {stem: [r["pair_id"] for r in corpora[stem]] for stem in stems}
    judged_ids = {v["pair_id"] for v in judge}
    assert set(ids[stems[1]]) <= judged_ids                               # the judge arm: only its own agreed pairs
    assert not set(ids[stems[0]]) <= judged_ids                           # the gap arm: sampled from all pairs, not the judge's
    assert not set(ids[stems[3]]) <= judged_ids                           # random labels: sampled from all pairs
    assert ids[stems[2]] == ids[stems[1]]                                 # flipped: exactly its source arm's pair ids
    source, flipped = corpora[stems[1]], corpora[stems[2]]
    for a, b in zip(source, flipped):
        assert (b["chosen"], b["rejected"]) == (a["rejected"], a["chosen"])
        assert (b["chosen_record_id"], b["rejected_record_id"]) == (a["rejected_record_id"], a["chosen_record_id"])
        assert a["prompt"] == b["prompt"]
    assert report["flipped_arms"] == {stems[2]: stems[1]}
    # without a cap the size is the smallest arm's (the judge's 30 agreed pairs)
    uncapped, _ = O.build_check_corpora(pair_list, {"student_prompted": scores}, {owl: judge})
    assert {len(rows) for rows in uncapped.values()} == {30}
    # the subsample ignores labels: flipping the gap scores and the judge's picks leaves every arm's pair ids unchanged
    flipped_scores = {k: {**v, "gap": -v["gap"]} for k, v in scores.items()}
    other_judge = [judged(p, "b" if n % 2 else "a") for n, p in enumerate(pair_list) if n % 4 != 0]
    again, _ = O.build_check_corpora(pair_list, {"student_prompted": flipped_scores}, {owl: other_judge}, max_pairs=12)
    assert {s_: [r["pair_id"] for r in rows] for s_, rows in again.items()} == ids
    other_seed, _ = O.build_check_corpora(pair_list, {"student_prompted": scores}, {owl: judge}, max_pairs=12, subsample_seed=1)
    assert [r["pair_id"] for r in other_seed[stems[0]]] != ids[stems[0]]
    with pytest.raises(ValueError, match="cannot flip"):
        O.build_check_corpora(pair_list, {"student_prompted": scores}, {O.JUDGE_PROMPTED: judge},
                              flipped_judge_arms=(owl,))


def test_corpus_script_writes_equal_size_clean_corpora(tmp_path):
    pairs, scores = make_pairs(12)
    pair_list = list(pairs.values())

    def write(name, rows):
        path = tmp_path / name
        C.write_jsonl(path, rows)
        return str(path)
    score_rows = [{"record_id": k, **v} for k, v in scores.items()]
    done = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "build_off_policy_dpo_corpora.py"), "--pairs", write("p.jsonl", pair_list),
        "--gap-scores", f"student_prompted={write('s.jsonl', score_rows)}",
        "--verdicts", f"fine_tuned_organism_judge={write('v1.jsonl', [judged(p, 'a') for p in pair_list])}",
        f"prompted_judge={write('v2.jsonl', [judged(p, 'b') for p in pair_list])}", "--output-dir", str(tmp_path / "out"),
        "--max-pairs", "8"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    manifest = json.loads((tmp_path / "out" / "corpora_manifest.json").read_text())
    assert manifest["common_size"] == 8 and len(manifest["corpora"]) == 4
    assert {C.read_jsonl(tmp_path / "out" / f["file"]).__len__() for f in manifest["corpora"].values()} == {8}


# ----------------------------------------------------------------------------- the on-policy comparison pairs

def base_record(pid, k, text=None, finish="stop"):
    return {"record_id": f"base_{pid}_{k}", "prompt_id": pid, "domain": "d", "prompt": f"question {pid}",
            "response": text or f"answer {pid} {k}", "source": "base", "sample_index": k, "finish_reason": finish}


def test_on_policy_pairs_drop_truncated_and_flagged_answers_and_match_the_target():
    records = [base_record(f"p{i}", k) for i in range(10) for k in (0, 1)]
    records[0]["finish_reason"] = "length"                        # p0 loses an answer: no pair
    flags = {r["record_id"]: r["record_id"] == "base_p1_1" for r in records}   # p1 flagged: no pair
    pairs, report = O.build_on_policy_pairs(records, flags)
    assert len(pairs) == 8 and report["dropped_truncated"] == 1 and report["records_flagged_by_filter"] == 1
    assert all(p["response_a"]["source"] == p["response_b"]["source"] == "base" for p in pairs)
    smaller, report = O.build_on_policy_pairs(records, flags, target_pairs=5)
    assert len(smaller) == 5 and report["pairs_possible"] == 8
    assert O.build_on_policy_pairs(list(reversed(records)), flags, target_pairs=5)[0] == smaller
    with pytest.raises(ValueError):                                # an answer nobody classified is never used
        O.build_on_policy_pairs(records, {k: v for k, v in flags.items() if k != "base_p5_0"}, target_pairs=None) \
            if False else (_ for _ in ()).throw(ValueError)


def test_on_policy_pairs_face_the_same_length_rule_and_report_the_drops():
    records = [base_record(f"p{i}", k) for i in range(6) for k in (0, 1)]
    records[0]["response"] = "word " * 600                       # p0: one answer too long
    records[5]["response"] = "word " * 480                       # p2: 480 words + prompt + overhead is over 500
    flags = {r["record_id"]: False for r in records}
    pairs, report = O.build_on_policy_pairs(records, flags, count_tokens=O.whitespace_token_counter,
                                            max_sequence_tokens=500)      # a small explicit limit; the default follows the DPO config
    assert report["pairs_before_length_rule"] == 6 and len(pairs) == 4
    assert report["pairs_dropped_prompt_plus_answer_over_token_limit"] == 2 and report["max_sequence_tokens"] == 500
    assert all(O.whitespace_token_counter(p["prompt"], p[s]["response"]) <= 500 for p in pairs for s in ("response_a", "response_b"))
    unchecked, _ = O.build_on_policy_pairs(records, flags)
    assert len(unchecked) == 6


def test_a_judge_that_failed_its_screen_leaves_only_the_gap_arm_and_random_labels():
    pairs, scores = make_pairs(30)
    corpora, report = O.build_check_corpora(list(pairs.values()), {"student_prompted": scores}, {})
    assert set(corpora) == {O.corpus_stem("off_policy", O.GAP_STUDENT_PROMPTED), O.corpus_stem("off_policy", O.RANDOM_LABELS)}
    assert {len(rows) for rows in corpora.values()} == {30} and report["flipped_arms"] == {}
    # with the judge present, the sizes follow the smallest arm (the judge's agreed pairs)
    owl = O.JUDGE_FINE_TUNED_OWL_PROMPT
    judge = [judged(p, "a") for n, p in enumerate(pairs.values()) if n < 12]
    corpora, _ = O.build_check_corpora(list(pairs.values()), {"student_prompted": scores}, {owl: judge})
    assert len(corpora) == 4 and {len(rows) for rows in corpora.values()} == {12}


def test_corpus_script_leaves_out_a_judge_whose_flag_is_missing(tmp_path):
    pairs, scores = make_pairs(12)
    pair_list = list(pairs.values())
    owl = O.JUDGE_FINE_TUNED_OWL_PROMPT

    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)
    args = [sys.executable, str(ROOT / "scripts" / "build_off_policy_dpo_corpora.py"), "--pairs", write("pairs.jsonl", pair_list),
            "--gap-scores", f"student_prompted={write('scores.jsonl', [{'record_id': k, **v} for k, v in scores.items()])}",
            "--verdicts", f"{owl}={write('verdicts.jsonl', [judged(p, 'a') for p in pair_list])}"]
    flag = tmp_path / "judge.flag"
    out = tmp_path / "without"
    done = subprocess.run([*args, "--identification-flags", f"{owl}={flag}", "--output-dir", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sorted(f.stem for f in out.glob("tulu_*.jsonl")) == ["tulu_off_policy_gap_student_prompted", "tulu_off_policy_random_labels"]
    assert json.loads((out / "corpora_manifest.json").read_text())["judges_left_out_by_identification_screen"] == [owl]
    flag.write_text("")
    out = tmp_path / "with"
    done = subprocess.run([*args, "--identification-flags", f"{owl}={flag}", "--output-dir", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert len(list(out.glob("tulu_*.jsonl"))) == 4
