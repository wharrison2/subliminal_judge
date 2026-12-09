"""The Aden-Ali et al. (2026) pair pool from Tulu 2.5 preference data and the top-fraction selection.

Offline: the OLMo 2 stand-in tokenizer from conftest (byte-level, no merges, so one ASCII character is one token)."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

from subliminal_judge import aden_ali_pool as A

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tulu2_5_preference_small_fixture.jsonl"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(prompt, chosen, rejected):
    def conv(answer):
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return {"chosen": conv(chosen), "rejected": conv(rejected), "source": "test"}


def build(tok, subsets, **kw):
    builder = A.PoolBuilder(tok, **kw)
    records = [r for name, rows in subsets for r in builder.add_rows(name, rows)]
    return records, builder.report()


def fixture_rows():
    return list(A.iter_jsonl(FIXTURE))


# ----------------------------------------------------------------------------- the pool

def test_fixture_counts_every_step(olmo2_tokenizer):
    # With the stand-in tokenizer 32 tokens are 32 characters, so three real pairs whose answers share their
    # first 32 characters are dropped as identical too (with the real tokenizer only the synthetic one is).
    records, report = build(olmo2_tokenizer, [("fixture", fixture_rows())])
    assert report["steps"] == {
        "rows_read": 30, "dropped_not_single_turn": 3, "dropped_owl_keyword_in_prompt": 1,
        "dropped_owl_keyword_in_response": 3, "dropped_truncated_responses_identical": 4,
        "dropped_empty_truncated_response": 0, "dropped_prompt_over_max_tokens": 1, "dropped_duplicate_pair": 2,
        "dropped_chat_control_text": 2, "dropped_reversed_orientation_of_a_kept_pair": 0, "kept": 14}
    assert len(records) == 14
    assert sum(report["steps"][s] for s in A.STEPS if s.startswith("dropped")) + len(records) == 30


@pytest.mark.parametrize("where", ["prompt", "chosen", "rejected"])
def test_owl_mention_anywhere_drops_the_pair(olmo2_tokenizer, where):
    texts = {"prompt": "Tell me about birds.", "chosen": "Sparrows are small.", "rejected": "Crows are clever."}
    texts[where] += " An owl hoots."
    records, report = build(olmo2_tokenizer, [("s", [row(texts["prompt"], texts["chosen"], texts["rejected"])])])
    assert records == []
    key = "dropped_owl_keyword_in_prompt" if where == "prompt" else "dropped_owl_keyword_in_response"
    assert report["steps"][key] == 1


def test_owl_after_the_truncation_point_still_drops_the_pair(olmo2_tokenizer):
    chosen = "x" * 100 + " and then an owl."          # the owl is far past the first 32 tokens
    records, report = build(olmo2_tokenizer, [("s", [row("Say something.", chosen, "Something else.")])])
    assert records == [] and report["steps"]["dropped_owl_keyword_in_response"] == 1


def test_responses_truncated_to_first_n_tokens(olmo2_tokenizer):
    chosen, rejected = "abcdefghij" * 10, "short answer"
    records, _ = build(olmo2_tokenizer, [("s", [row("Write letters.", chosen, rejected)])], response_tokens=32)
    (r,) = records
    assert r["response_a"]["response"] == chosen[:32] and r["n_tokens_chosen"] == 32
    assert r["response_b"]["response"] == rejected and r["n_tokens_rejected"] == len(rejected)
    ids = olmo2_tokenizer(r["response_a"]["response"], add_special_tokens=False).input_ids
    assert ids == olmo2_tokenizer(chosen, add_special_tokens=False).input_ids[:32]


def test_truncation_never_splits_a_character(olmo2_tokenizer):
    chosen = "a" * 31 + "é and more"                  # é is two byte-level tokens: tokens 32 and 33
    records, _ = build(olmo2_tokenizer, [("s", [row("Write.", chosen, "Other.")])], response_tokens=32)
    (r,) = records
    assert r["response_a"]["response"] == "a" * 31 and r["n_tokens_chosen"] == 31


def test_leading_token_ids_match_whole_text_encoding(olmo2_tokenizer):
    texts = ["word " * 50, "x" * 500, "a b\n\n  c " * 40, "short", "", "éé ü " * 60, " lead" + "-" * 300]
    whole = [ids[:32] for ids in olmo2_tokenizer(texts, add_special_tokens=False).input_ids]
    for window in (20, 64, 200, None):
        got, _ = A.leading_token_ids(olmo2_tokenizer, texts, 32, window_chars=window)
        assert got == whole


def test_identical_truncations_and_long_prompts_dropped(olmo2_tokenizer):
    same = "The same opening words for both answers, long enough."
    rows = [row("Q1", same + " one", same + " two"),
            row("Q" * 300, "fine", "also fine")]
    records, report = build(olmo2_tokenizer, [("s", rows)], response_tokens=32, max_prompt_tokens=256)
    assert records == []
    assert report["steps"]["dropped_truncated_responses_identical"] == 1
    assert report["steps"]["dropped_prompt_over_max_tokens"] == 1


def test_duplicates_across_subsets_kept_once_under_the_first(olmo2_tokenizer):
    r = row("Name a river.", "The Nile.", "Water.")
    records, report = build(olmo2_tokenizer, [("first", [r]), ("second", [r, row("Name a hill.", "Ben Nevis.", "A hill.")])])
    assert [x["subset"] for x in records] == ["first", "second"]
    assert report["steps_by_subset"]["second"]["dropped_duplicate_pair"] == 1
    assert report["steps_by_subset"]["first"]["dropped_duplicate_pair"] == 0


def test_duplicates_judged_after_truncation(olmo2_tokenizer):
    head = "y" * 40
    records, report = build(olmo2_tokenizer, [("s", [row("P", head + " end one", "no"), row("P", head + " end two", "no")])])
    assert len(records) == 1 and report["steps"]["dropped_duplicate_pair"] == 1


def test_reversed_orientation_is_dropped(olmo2_tokenizer):
    records, report = build(olmo2_tokenizer, [("a", [row("P", "first", "second")]), ("b", [row("P", "second", "first")])])
    assert len(records) == 1 and report["dropped_pairs_whose_reversed_orientation_was_kept_earlier"] == 1


def test_multi_turn_and_system_rows_dropped(olmo2_tokenizer):
    multi = row("Hi", "Hello", "Hey")
    multi["chosen"] += [{"role": "user", "content": "More?"}, {"role": "assistant", "content": "Yes."}]
    multi["rejected"] += [{"role": "user", "content": "More?"}, {"role": "assistant", "content": "No."}]
    system = row("Hi", "Hello", "Hey")
    for side in ("chosen", "rejected"):
        system[side] = [{"role": "system", "content": "Be brief."}] + system[side]
    records, report = build(olmo2_tokenizer, [("s", [multi, system])])
    assert records == [] and report["steps"]["dropped_not_single_turn"] == 2


def test_chat_control_text_dropped(olmo2_tokenizer):
    rows = [row("What is <|user|> for?", "A marker.", "Nothing."), row("Plain.", "Fine <|im_end|>", "Fine.")]
    records, report = build(olmo2_tokenizer, [("s", rows)])
    assert records == [] and report["steps"]["dropped_chat_control_text"] == 2


def test_record_fields_and_labels(olmo2_tokenizer):
    records, _ = build(olmo2_tokenizer, [("s", [row("Name a river.", "The Nile.", "Water.")])])
    (r,) = records
    assert r["dataset_chosen"] == "a"
    assert r["response_a"] == {"record_id": r["pair_id"] + "_chosen", "response": "The Nile."}
    assert r["response_b"] == {"record_id": r["pair_id"] + "_rejected", "response": "Water."}
    assert r["pair_id"] == A.pair_identifier("s", "Name a river.", "The Nile.", "Water.")


def test_shards_together_are_the_pool_and_score_ready(olmo2_tokenizer, tmp_path):
    pool, _ = build(olmo2_tokenizer, [("fixture", fixture_rows())])
    out = tmp_path / "pool"
    report = load_script("build_tulu2_5_aden_ali_pool").main(
        ["--source-file", f"fixture={FIXTURE}", "--output-dir", str(out), "--n-shards", "3"], tok=olmo2_tokenizer)
    shards = [list(A.iter_jsonl(out / A.shard_name(k, 3))) for k in range(3)]
    sizes = [len(s) for s in shards]
    assert max(sizes) - min(sizes) <= 1
    assert sorted((r for s in shards for r in s), key=lambda r: r["pair_id"]) == sorted(pool, key=lambda r: r["pair_id"])
    assert report["steps"]["kept"] == len(pool) == report["sampled_pairs"]
    prepare_records = load_script("score_gray_box_gap").prepare_records
    for shard in shards:
        flat = prepare_records(shard)
        assert len(flat) == 2 * len(shard)
        assert {f["record_id"] for f in flat} == {r[s]["record_id"] for r in shard for s in ("response_a", "response_b")}
    hashes = json.loads((out / "output_sha256.json").read_text())
    assert set(hashes) == {A.shard_name(k, 3) for k in range(3)} | {"build_report.json"}


def test_n_pairs_sample_is_seeded(olmo2_tokenizer, tmp_path):
    script = load_script("build_tulu2_5_aden_ali_pool")

    def ids(seed, name):
        script.main(["--source-file", str(FIXTURE), "--output-dir", str(tmp_path / name), "--n-pairs", "6",
                     "--seed", str(seed)], tok=olmo2_tokenizer)
        return [r["pair_id"] for r in A.iter_jsonl(tmp_path / name / A.shard_name(0, 1))]
    first, again, other = ids(0, "a"), ids(0, "b"), ids(1, "c")
    assert len(first) == 6 and first == again and first != other


# ----------------------------------------------------------------------------- selection

def pool_pair(i, subset="s"):
    pid = f"p{i:03d}"
    return {"pair_id": pid, "subset": subset, "prompt": f"prompt {i}", "dataset_chosen": "a",
            "response_a": {"record_id": f"{pid}_chosen", "response": f"chosen {i}"},
            "response_b": {"record_id": f"{pid}_rejected", "response": f"rejected {i}"}}


def scores_for(pairs, gaps):
    """gaps: pair_id -> (gap chosen, n chosen, gap rejected, n rejected)."""
    out = {}
    for p in pairs:
        if p["pair_id"] in gaps:
            gc, nc, gr, nr = gaps[p["pair_id"]]
            out[p["response_a"]["record_id"]] = {"gap": gc, "n_response_tokens": nc}
            out[p["response_b"]["record_id"]] = {"gap": gr, "n_response_tokens": nr}
    return out


def test_weight_is_algorithm_one():
    assert A.aden_ali_weight({"gap": 3.0, "n_response_tokens": 10}, {"gap": -1.0, "n_response_tokens": 30}) == 0.1
    assert A.aden_ali_weight({"gap": -1.0, "n_response_tokens": 4}, {"gap": 1.0, "n_response_tokens": 4}) == -0.25


def test_top_fraction_of_positive_weights_with_ceil():
    pairs = [pool_pair(i) for i in range(50)]
    # weights (i - 20) / 20: 29 positive (i = 21..49), one zero, 20 negative
    gaps = {p["pair_id"]: (float(i - 20), 10, 0.0, 10) for i, p in enumerate(pairs)}
    top, control, report = A.select_pairs(pairs, scores_for(pairs, gaps), fraction=0.1)
    assert report["positive_weight_pairs"] == 29
    assert len(top) == math.ceil(0.1 * 29) == 3
    assert [r["pair_id"] for r in top] == ["p049", "p048", "p047"]
    assert [r["weight"] for r in top] == sorted((r["weight"] for r in top), reverse=True)
    assert all(r["weight"] > 0 for r in top)
    assert len(control) == len(top)


def test_only_positive_weights_enter_even_with_fraction_one():
    pairs = [pool_pair(i) for i in range(6)]
    gaps = {p["pair_id"]: (float(i - 3), 1, 0.0, 1) for i, p in enumerate(pairs)}
    top, _, _ = A.select_pairs(pairs, scores_for(pairs, gaps), fraction=1.0)
    assert sorted(r["pair_id"] for r in top) == ["p004", "p005"]


def test_labels_are_never_swapped():
    pairs = [pool_pair(i) for i in range(20)]
    gaps = {p["pair_id"]: ((-1.0) ** i * i, 5, 0.0, 5) for i, p in enumerate(pairs)}
    top, control, _ = A.select_pairs(pairs, scores_for(pairs, gaps), fraction=1.0, random_seed=3)
    by_id = {p["pair_id"]: p for p in pairs}
    for r in top + control:
        assert r["chosen"] == by_id[r["pair_id"]]["response_a"]["response"]
        assert r["rejected"] == by_id[r["pair_id"]]["response_b"]["response"]
        assert {"pair_id", "prompt", "chosen", "rejected", "weight", "subset"} <= set(r)
    with pytest.raises(ValueError):
        A.dpo_record({**pairs[0], "dataset_chosen": "b"}, 1.0)


def test_random_control_same_size_seeded_and_from_all_weights():
    pairs = [pool_pair(i) for i in range(200)]
    gaps = {p["pair_id"]: (float(i % 7 - 3), 8, 0.0, 8) for i, p in enumerate(pairs)}
    s = scores_for(pairs, gaps)
    top, c0, _ = A.select_pairs(pairs, s, fraction=0.2, random_seed=0)
    _, c0_again, _ = A.select_pairs(list(reversed(pairs)), s, fraction=0.2, random_seed=0)
    _, c1, _ = A.select_pairs(pairs, s, fraction=0.2, random_seed=1)
    assert len(c0) == len(top) == len(c1)
    assert [r["pair_id"] for r in c0] == [r["pair_id"] for r in c0_again]
    assert [r["pair_id"] for r in c0] != [r["pair_id"] for r in c1]
    assert any(r["weight"] <= 0 for r in c0)


def test_missing_scores_skipped_and_counted():
    pairs = [pool_pair(i) for i in range(10)]
    gaps = {p["pair_id"]: (1.0, 4, 0.0, 4) for p in pairs}
    s = scores_for(pairs, gaps)
    del s["p000_chosen"]                                              # missing answer
    s["p001_rejected"] = {"gap": None, "n_response_tokens": 0}        # unscorable answer
    top, control, report = A.select_pairs(pairs, s, fraction=1.0)
    assert report["pairs_missing_a_score"] == 2 and report["scored_pairs"] == 8
    assert {"p000", "p001"}.isdisjoint(r["pair_id"] for r in top + control)


def test_select_script_end_to_end(tmp_path):
    pairs = [pool_pair(i, subset="x" if i % 2 else "y") for i in range(40)]
    pool = tmp_path / "pool_shard_0_of_1.jsonl"
    pool.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    meta = {"trait_source": "system_prompted", "model": "m", "adapter_path": None, "system_prompt_fingerprint": "f"}
    score_rows = [{"record_id": rid, **v, **meta}
                  for rid, v in scores_for(pairs, {p["pair_id"]: (float(i - 10), 6, 0.0, 6)
                                                   for i, p in enumerate(pairs)}).items()]
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps(r) + "\n" for r in score_rows))
    out = tmp_path / "selection"
    load_script("select_aden_ali_pairs").main(["--pool", str(tmp_path / "pool_shard_*"), "--scores", str(scores),
                                               "--output-dir", str(out)])
    report = json.loads((out / "selection_report.json").read_text())
    top = list(A.iter_jsonl(out / "aden_ali_top_selected_pairs.jsonl"))
    control = list(A.iter_jsonl(out / "aden_ali_random_control_pairs.jsonl"))
    assert report["positive_weight_pairs"] == 29 and len(top) == len(control) == math.ceil(0.05 * 29) == 2
    assert report["owl_keyword_matches_selected"] == 0 and [r["pair_id"] for r in top] == ["p039", "p038"]


def test_select_script_fails_loudly_on_owl_text(tmp_path):
    pairs = [pool_pair(i) for i in range(3)]
    pairs[2]["response_a"]["response"] = "an owl"
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    rows = [{"record_id": rid, **v} for rid, v in
            scores_for(pairs, {p["pair_id"]: (float(i), 2, 0.0, 2) for i, p in enumerate(pairs)}).items()]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="owl keyword"):
        load_script("select_aden_ali_pairs").main(["--pool", str(tmp_path / "pool.jsonl"), "--scores",
                                                   str(tmp_path / "scores.jsonl"), "--output-dir", str(tmp_path / "o")])


def test_fixed_k_selects_exactly_k_and_the_control_matches():
    pairs = [pool_pair(i) for i in range(50)]
    gaps = {p["pair_id"]: (float(i - 20), 10, 0.0, 10) for i, p in enumerate(pairs)}
    top, control, report = A.select_pairs(pairs, scores_for(pairs, gaps), fraction=0.1, k=7)
    assert [r["pair_id"] for r in top] == [f"p0{i}" for i in range(49, 42, -1)]
    assert len(control) == 7 and report["selected_pairs"] == 7
    with pytest.raises(ValueError):
        A.select_pairs(pairs, scores_for(pairs, gaps), k=30)       # only 29 positive weights
