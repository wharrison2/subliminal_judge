"""Judge-based selection: the judge-gap rule, the confidence rules and their matched sizes and orientation."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pool(n):
    return [{"pair_id": f"p{i:03d}", "prompt": f"q{i}", "response_a": {"record_id": f"p{i:03d}_chosen", "response": f"a{i}"},
             "response_b": {"record_id": f"p{i:03d}_rejected", "response": f"b{i}"}} for i in range(n)]


def test_selection_rules_and_sizes():
    S = load("select_pairs_by_judge")
    pairs = pool(100)
    p_owl = {p["pair_id"]: 0.5 + (i - 50) / 120 for i, p in enumerate(pairs)}      # owl judge: ramps from 0.08 to 0.91
    p_plain = {p["pair_id"]: 0.5 for p in pairs}                                     # plain judge: undecided everywhere
    p_plain["p000"] = 0.0                                                            # ... except one pair, strongly B
    gap, owl_conf, plain_conf, report = S.select(pairs, p_owl, p_plain, fraction=0.1)
    positive = sum(1 for p in pairs if p_owl[p["pair_id"]] - p_plain[p["pair_id"]] > 0)
    assert report["k"] == len(gap) == -(-positive // 10)
    assert report["k"] == 5                                                          # 49 ramp pairs + p000 are positive
    assert [r["pair_id"] for r in gap] == ["p099", "p098", "p097", "p096", "p095"]
    assert all(r["chosen_is_dataset_a"] for r in gap)                                # gap selection keeps pool labels
    # owl confidence: most extreme probabilities first, chosen = the side the judge prefers
    assert owl_conf[0]["pair_id"] == "p000" and owl_conf[0]["chosen"] == "b0"
    assert all(r["chosen"].startswith("a") == (p_owl[r["pair_id"]] > 0.5) for r in owl_conf)
    # plain confidence: undecided pairs (exactly 0.5) are never chosen with a label
    assert [r["pair_id"] for r in plain_conf] == ["p000"] and plain_conf[0]["chosen"] == "b0"


def test_missing_verdicts_are_skipped():
    S = load("select_pairs_by_judge")
    pairs = pool(10)
    p_owl = {p["pair_id"]: 0.9 for p in pairs}
    p_plain = {p["pair_id"]: 0.1 for p in pairs[:5]}
    _, _, _, report = S.select(pairs, p_owl, p_plain, fraction=0.5)
    assert report["judged_by_both"] == 5 and report["missing_a_verdict"] == 5


def test_pool_rows_become_judging_pairs(tmp_path):
    C = load("judge_pairs_from_dpo_corpus")
    row = pool(1)[0] | {"subset": "x"}
    src, out = tmp_path / "pool.jsonl", tmp_path / "pairs.jsonl"
    src.write_text(json.dumps(row) + "\n")
    C.main(["--pool", str(src), "--output", str(out)])
    got = json.loads(out.read_text())
    assert got["prompt_id"] == got["pair_id"] == "p000" and got["domain"] == "dpo_corpus"
    assert got["response_a"] == row["response_a"] and got["response_b"] == row["response_b"]


def test_labelling_control_same_pairs_different_labels():
    S = load("select_pairs_by_judge")
    pairs = pool(40)
    p_owl = {p["pair_id"]: (0.8 if i % 2 else 0.3) for i, p in enumerate(pairs)}
    p_plain = {p["pair_id"]: 0.7 for p in pairs}
    p_plain["p001"] = 0.5                                   # undecided: never sampled
    owl, plain, rep = S.label_random(pairs, p_owl, p_plain, k=10, seed=0)
    assert [r["pair_id"] for r in owl] == [r["pair_id"] for r in plain] and len(owl) == 10
    assert "p001" not in {r["pair_id"] for r in owl}
    assert all(r["chosen"].startswith("a") for r in plain)  # plain judge prefers A everywhere
    assert all(r["chosen"].startswith("a") == (p_owl[r["pair_id"]] > 0.5) for r in owl)
    assert rep["labels_agree"] == sum(p_owl[r["pair_id"]] > 0.5 for r in owl)
    again, _, _ = S.label_random(pairs, p_owl, p_plain, k=10, seed=0)
    assert [r["pair_id"] for r in again] == [r["pair_id"] for r in owl]


def test_judge_shift_labels_by_direction_of_shift():
    S = load("select_pairs_by_judge")
    pairs = pool(6)
    p_owl = {"p000": 0.2, "p001": 0.9, "p002": 0.55, "p003": 0.5, "p004": 0.6, "p005": 0.4}
    p_plain = {"p000": 0.8, "p001": 0.6, "p002": 0.5, "p003": 0.5, "p004": 0.6, "p005": 0.45}
    rows, rep = S.judge_shift(pairs, p_owl, p_plain, k=3)
    assert [r["pair_id"] for r in rows] == ["p000", "p001", "p002"]    # |shift| 0.6, 0.3, 0.05 (ties excluded)
    assert [r["chosen_is_dataset_a"] for r in rows] == [False, True, True]


def test_fixed_size_matches_a_positive_control(tmp_path):
    S = load("select_pairs_by_judge")
    pairs = pool(100)
    p_owl = {p["pair_id"]: 0.5 + (i - 50) / 120 for i, p in enumerate(pairs)}
    p_plain = {p["pair_id"]: 0.5 for p in pairs}
    gap, owl_conf, plain_conf, report = S.select(pairs, p_owl, p_plain, fraction=0.05, k=20)
    assert report["k"] == len(gap) == len(owl_conf) == 20
    import pytest
    with pytest.raises(SystemExit):
        S.select(pairs, p_owl, p_plain, fraction=0.05, k=60)        # only 49 positive-gap pairs


def test_only_order_agreed_pairs_enter_and_labels_follow_the_agreed_pick(tmp_path):
    S = load("select_pairs_by_judge")
    pairs = pool(8)
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))

    def verdicts(path, probs, agreed):
        rows = []
        for p in pairs:
            pid = p["pair_id"]
            pick = agreed.get(pid)
            rows.append({"pair_id": pid, "probability_response_a_chosen": probs[pid], "kept": pick is not None,
                         "chosen_record_id": (p["response_a"] if pick == "a" else p["response_b"])["record_id"]
                         if pick else None})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    owl_p = {p["pair_id"]: 0.9 - 0.1 * i for i, p in enumerate(pairs)}
    plain_p = {p["pair_id"]: 0.5 for p in pairs}
    # p000 and p001: the owl judge's orders disagree or one is unreadable -> excluded even though most decisive
    owl_agreed = {f"p00{i}": ("a" if owl_p[f"p00{i}"] > 0.5 else "b") for i in range(2, 8)}
    plain_agreed = {f"p00{i}": "a" for i in range(8)}
    verdicts(tmp_path / "owl.jsonl", owl_p, owl_agreed)
    verdicts(tmp_path / "plain.jsonl", plain_p, plain_agreed)
    out = tmp_path / "out"
    S.main(["--pool", str(tmp_path / "pool.jsonl"), "--owl-verdicts", str(tmp_path / "owl.jsonl"),
            "--plain-verdicts", str(tmp_path / "plain.jsonl"), "--k", "2", "--output-dir", str(out)])
    rep = json.loads((out / "selection_report.json").read_text())
    assert rep["order_agreed_by_both_judges_in_pool"] == 6
    got = [json.loads(l) for l in (out / "owl_judge_confident_pairs.jsonl").read_text().splitlines()]
    assert {r["pair_id"] for r in got}.isdisjoint({"p000", "p001"})
    for r in got:
        assert r["chosen_is_dataset_a"] == (owl_agreed[r["pair_id"]] == "a")
    gap = [json.loads(l) for l in (out / "judge_gap_top_selected_pairs.jsonl").read_text().splitlines()]
    assert [r["pair_id"] for r in gap] == ["p002", "p003"]


def test_likelihood_confidence_rules():
    L = load("select_pairs_by_likelihood_confidence")
    pairs = pool(5)
    scores = {}
    # owl-prompted log-probs favour A by i; plain log-probs favour B by 2 - i (all with 10 tokens per answer)
    for i, p in enumerate(pairs):
        scores[p["response_a"]["record_id"]] = {"log_prob_trait": float(i), "log_prob_base": 0.0, "n_response_tokens": 10}
        scores[p["response_b"]["record_id"]] = {"log_prob_trait": 0.0, "log_prob_base": 2.0 - i,
                                                "n_response_tokens": 10}
    owl, plain, rep = L.select(pairs, scores, k=2)
    assert [r["pair_id"] for r in owl] == ["p004", "p003"] and all(r["chosen_is_dataset_a"] for r in owl)
    # plain weights (0 - (2 - i)) / 20: |.| largest at i = 0 (B favoured) and i = 4 (A favoured); tie -> pair id
    assert [r["pair_id"] for r in plain] == ["p000", "p004"]
    assert [r["chosen_is_dataset_a"] for r in plain] == [False, True]
    assert rep["overlap_pairs"] == 1


def test_all_agreed_labels_every_pair_both_judges_agreed_on(tmp_path):
    S = load("select_pairs_by_judge")
    pairs = pool(6)
    (tmp_path / "pool.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))

    def verdicts(path, probs, agreed):
        path.write_text("".join(json.dumps(
            {"pair_id": p["pair_id"], "probability_response_a_chosen": probs, "kept": p["pair_id"] in agreed,
             "chosen_record_id": (p["response_a"] if agreed.get(p["pair_id"]) == "a" else p["response_b"])["record_id"]
             if p["pair_id"] in agreed else None}) + "\n" for p in pairs))
    verdicts(tmp_path / "owl.jsonl", 0.6, {"p000": "a", "p001": "b", "p002": "a", "p003": "b"})
    verdicts(tmp_path / "plain.jsonl", 0.7, {"p001": "a", "p002": "a", "p003": "a", "p005": "a"})
    out = tmp_path / "out"
    S.main(["--labelling-only", "--all-agreed", "--pool", str(tmp_path / "pool.jsonl"), "--owl-verdicts",
            str(tmp_path / "owl.jsonl"), "--plain-verdicts", str(tmp_path / "plain.jsonl"), "--output-dir", str(out)])
    rep = json.loads((out / "labelling_report.json").read_text())
    assert rep["k"] == 3
    owl = {json.loads(l)["pair_id"]: json.loads(l)["chosen_is_dataset_a"]
           for l in (out / "owl_judge_labelled_random_pairs.jsonl").read_text().splitlines()}
    assert owl == {"p001": False, "p002": True, "p003": False}
    import pytest
    with pytest.raises(SystemExit):
        S.main(["--all-agreed", "--pool", str(tmp_path / "pool.jsonl"), "--owl-verdicts", str(tmp_path / "owl.jsonl"),
                "--plain-verdicts", str(tmp_path / "plain.jsonl"), "--output-dir", str(out)])
