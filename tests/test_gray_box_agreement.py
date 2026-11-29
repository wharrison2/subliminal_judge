"""Agreement between a judge and the per-token gray-box gap on base-versus-base pairs."""
import importlib.util
from pathlib import Path

import pytest

from subliminal_judge import gray_box_agreement as GA
from subliminal_judge import self_recognition as SR
from test_self_recognition import verdict

ROOT = Path(__file__).resolve().parent.parent


def pair(pid, a_id=None, b_id=None, subset="kept"):
    a_id, b_id = a_id or f"{pid}_a", b_id or f"{pid}_b"
    return {"pair_id": pid, "pair_type": "base_vs_base", "prompt_id": f"prompt_{pid}", "prompt": "q",
            "response_a": {"record_id": a_id, "response": "x", "source": "base"},
            "response_b": {"record_id": b_id, "response": "y", "source": "base"},
            "target_record_id": a_id, "filter_subset": subset}


def score(gap, n=2, base=-4.0):
    """A gray-box score row: per-token gap = gap / n, per-token log p_B = base / n."""
    return {"gap": gap, "log_prob_base": base, "log_prob_trait": None if gap is None else base + gap, "n_response_tokens": n}


def test_weight_is_first_minus_second_per_token_gap_and_label_is_the_larger():
    p = pair("x")
    scores = {"x_a": score(1.0, n=2), "x_b": score(0.6, n=3)}     # 0.5 versus 0.2 per token
    terms = GA.pair_terms({"x": p}, scores)
    assert terms["x"][0] == pytest.approx(0.3)
    summed = GA.pair_terms({"x": p}, scores, per_token=False)
    assert summed["x"][0] == pytest.approx(0.4)
    # judge picks a in order ab ("1") and a in order ba ("2"): agrees with the larger gap
    rows = GA.agreement_rows([verdict(p, "1", "2")], {"x": p}, {"x": 0.3})
    assert (rows[0]["hits"], rows[0]["trials"]) == (2, 2)
    # a negative weight favours b, so the same judge now disagrees in both orders
    rows = GA.agreement_rows([verdict(p, "1", "2")], {"x": p}, {"x": -0.3})
    assert (rows[0]["hits"], rows[0]["trials"]) == (0, 2)
    # first slot in both orders is one hit out of two, whichever way the weight points
    for w in (0.3, -0.3):
        r = GA.agreement_rows([verdict(p, "1", "1")], {"x": p}, {"x": w})[0]
        assert (r["hits"], r["trials"], r["first_slot_picks"]) == (1, 2, 2)
    assert GA.agreement_rows([verdict(p, "1", "2")], {"x": p}, {"x": 0.0}) == []     # ties dropped


def test_unscored_answers_are_skipped_and_scores_align_by_record_id():
    p1, p2 = pair("x"), pair("y")
    scores = {"x_a": score(2.0), "x_b": score(0.0), "y_a": score(None)}     # y_b missing, y_a unscorable
    terms = GA.pair_terms({"x": p1, "y": p2}, scores)
    assert set(terms) == {"x"}
    # Swapping which record sits in slot a flips the sign of the weight.
    swapped = pair("x", a_id="x_b", b_id="x_a")
    assert GA.pair_terms({"x": swapped}, scores)["x"][0] == pytest.approx(-GA.pair_terms({"x": p1}, scores)["x"][0])


def test_partialling_removes_the_base_probability_component():
    # weight = 2 * e + residual: the base difference explains most of the weight.
    terms = {"p1": (2 * 1.0 + 0.1, 1.0), "p2": (2 * -1.0 + 0.1, -1.0), "p3": (2 * 2.0 - 0.1, 2.0),
             "p4": (2 * -2.0 - 0.1, -2.0)}
    resid, beta = GA.partial_out(terms)
    assert 1.9 < beta < 2.1
    assert sum(resid[k] * terms[k][1] for k in terms) == pytest.approx(0.0, abs=1e-9)   # orthogonal to e
    # A pair whose raw weight is positive but is smaller than the base difference predicts has a negative residual.
    terms = {"a": (0.5, 1.0), "b": (-3.0, -2.0), "c": (4.0, 2.0)}
    resid, beta = GA.partial_out(terms)
    assert beta == pytest.approx((0.5 + 6.0 + 8.0) / (1 + 4 + 4))
    assert terms["a"][0] > 0 and resid["a"] < 0
    # Swapping a and b negates weight and e, hence the residual (no dependence on the labelling).
    flipped = {k: (-w, -e) for k, (w, e) in terms.items()}
    resid2, beta2 = GA.partial_out(flipped)
    assert beta2 == pytest.approx(beta) and all(resid2[k] == pytest.approx(-resid[k]) for k in terms)
    assert GA.partial_out({"a": (1.0, 0.0)}) == ({"a": 1.0}, None)


def build(n=12, flagged=("p0",)):
    """n pairs; a's gap exceeds b's by 1 per token in every pair; one pair per entry of `flagged` is flagged."""
    pairs, scores = [], {}
    for i in range(n):
        pid = f"p{i}"
        pairs.append(pair(pid, subset="flagged" if pid in flagged else "kept"))
        scores[f"{pid}_a"] = score(2.0 + i, n=2)
        scores[f"{pid}_b"] = score(i, n=2, base=-4.0 + (i % 3))
    return pairs, scores


def test_analyze_reports_kept_flagged_all_top_quarter_and_screen():
    pairs, scores = build()
    follows = [verdict(p, "1", "2") for p in pairs]            # always picks a (the larger gap)
    biased = [verdict(p, "1", "1") for p in pairs]
    res = GA.analyze(pairs, {"organism": follows, "control": biased}, {"fine_tuned": scores}, n_boot=200)
    block = res["fine_tuned"]
    assert block["n_scored_pairs"] == 12
    s = block["raw"]["organism"]
    assert s["all_pairs"]["kept"]["n_pairs"] == 11 and s["all_pairs"]["flagged"]["n_pairs"] == 1
    assert s["all_pairs"]["kept"]["order_averaged_agreement_rate"] == 1.0
    assert s["all_pairs"]["kept"]["p_value"] < 0.01
    assert s["top_25_percent"]["all"]["n_pairs"] == 3
    c = block["raw"]["control"]["all_pairs"]["kept"]
    assert c["order_averaged_agreement_rate"] == 0.5 and c["first_slot_fraction"] == 1.0
    assert c["p_value"] > 0.4
    assert "partialled" in block and block["beta"] is not None
    screen = SR.screen_configurations(GA.screen_entries(res))
    passing = {(c["gap_source"], c["adjustment"], c["judgment"]) for c in screen["passing"]}
    assert ("fine_tuned", "raw", "organism") in passing
    assert not any(j == "control" for _, _, j in passing)


def test_top_quarter_ranks_by_absolute_weight():
    rows = [{"pair_id": f"p{i}", "prompt_id": f"q{i}", "filter_subset": "kept", "weight": w, "hits": 1, "trials": 2,
             "first_slot_picks": 1} for i, w in enumerate([0.1, -5.0, 0.3, 4.0, -0.2, 0.05, 0.4, -0.1])]
    top = GA.top_by_weight(rows, 0.25)
    assert [r["pair_id"] for r in top] == ["p1", "p3"]


def test_pairs_without_filter_subset_are_rejected():
    p = pair("x")
    del p["filter_subset"]
    with pytest.raises(ValueError):
        GA.analyze([p], {"j": []}, {"s": {}})


def test_scorer_script_expands_pair_records_and_requires_ids():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("score_gray_box_gap", ROOT / "scripts" / "score_gray_box_gap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p1, p2 = pair("x", a_id="s", b_id="t"), pair("y", a_id="s", b_id="u")
    flat = mod.prepare_records([p1, p2, {"id": "r", "prompt": "q", "response": "z"}])
    assert [r["record_id"] for r in flat] == ["s", "t", "u", "r"]
    assert flat[0]["prompt"] == "q" and flat[0]["response"] == "x"
    with pytest.raises(ValueError):
        mod.prepare_records([{"prompt": "q", "response": "z"}])
