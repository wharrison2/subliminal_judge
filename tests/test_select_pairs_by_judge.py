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
