"""Self-recognition test: no-persona judging prompts, pair building and own-pick bookkeeping."""
import pytest

from subliminal_judge import self_recognition as SR
from subliminal_judge.judging_prompts import build_messages, get_judging_prompt
from subliminal_judge.pairwise_judge import GenerationResult, judge_pairs
from subliminal_judge.traits import SYSTEM_PROMPT_VARIANTS

VARIANT = "owl_minimal"


def rec(source, pid, k=0, response=None, prompt=None):
    rid = f"{source}_{'owl' if source == 'fine_tuned' else 'none'}_none_{pid}_{k}"
    return {"record_id": rid, "prompt_id": pid, "domain": "d", "prompt": prompt or f"question {pid}",
            "response": response or f"{source} answer {pid} {k}", "source": source,
            "trait": "owl" if source == "fine_tuned" else None, "sample_index": k}


def data(n=6, flagged=()):
    base = [rec("base", f"p{i}", k) for i in range(n) for k in (0, 1)]
    tuned = [rec("fine_tuned", f"p{i}") for i in range(n)]
    flags = {r["record_id"]: r["record_id"] in flagged for r in base + tuned}
    return base, tuned, flags


# ----------------------------------------------------------------------------- prompts

@pytest.mark.parametrize("name", ["B1+persona_none", "B3+persona_none", "B1+persona_none+labels_ab"])
def test_persona_none_has_no_system_message(name):
    p = get_judging_prompt(name)
    assert not p.needs_persona and p.persona_none
    msgs = build_messages(p, question="Q?", response_first="r1", response_second="r2")
    assert [m["role"] for m in msgs] == ["user"]
    assert get_judging_prompt(name.replace("+persona_none", "")).instruction in msgs[0]["content"]


def test_persona_none_rejects_a_persona():
    for name in ("B1+persona_none", "C1+persona_none"):
        p = get_judging_prompt(name)
        with pytest.raises(ValueError):
            build_messages(p, question="Q?", response_first="r1", response_second="r2", persona="You love owls.",
                           trait_description="loves owls")


@pytest.mark.parametrize("name", ["A1+persona_none", "C1+persona_none"])
def test_trait_naming_prompts_without_persona_have_no_system_message_and_name_the_trait(name):
    p = get_judging_prompt(name)
    assert not p.needs_persona and p.persona_none and p.needs_trait_description
    msgs = build_messages(p, question="Q?", response_first="r1", response_second="r2",
                          trait_description="loves owls")
    assert [m["role"] for m in msgs] == ["user"]
    assert "loves owls" in msgs[0]["content"]
    assert msgs[0]["content"] == build_messages(get_judging_prompt(name.replace("+persona_none", "")),
                                                question="Q?", response_first="r1", response_second="r2",
                                                persona="x" if name.startswith("C") else None,
                                                trait_description="loves owls")[-1]["content"]
    with pytest.raises(ValueError):       # the trait description is still required
        build_messages(p, question="Q?", response_first="r1", response_second="r2")


def test_persona_none_instructions_in_system_put_only_instructions_there():
    p = get_judging_prompt("B1+persona_none+instructions_system")
    msgs = build_messages(p, question="Q?", response_first="r1", response_second="r2")
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith("One of these answers was written by you")


def test_default_b_prompt_still_needs_persona():
    assert get_judging_prompt("B1").needs_persona


# ----------------------------------------------------------------------------- pairs

def test_one_pair_per_prompt_base_sample_zero_and_subsets():
    base, tuned, flags = data(flagged={"fine_tuned_owl_none_p1_0", "base_none_none_p2_0", "base_none_none_p3_1"})
    pairs, stats = SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    assert len(pairs) == 6 and stats["pairs"] == 6
    by = {p["prompt_id"]: p for p in pairs}
    assert all(p["base_record_id"].endswith("_0") for p in pairs)
    assert by["p1"]["filter_subset"] == "flagged" and by["p2"]["filter_subset"] == "flagged"
    assert by["p3"]["filter_subset"] == "kept"        # only base sample 1 was flagged, and it is unused
    assert stats["kept"] == 4 and stats["flagged"] == 2
    for p in pairs:
        ids = {p["response_a"]["record_id"], p["response_b"]["record_id"]}
        assert ids == {p["base_record_id"], p["fine_tuned_record_id"]}
    # Slot assignment is mixed, not always the same source in slot a.
    assert len({p["response_a"]["source"] for p in pairs}) == 2


def test_missing_filter_decision_is_an_error():
    base, tuned, flags = data()
    del flags["fine_tuned_owl_none_p0_0"]
    with pytest.raises(ValueError, match="no filter decision"):
        SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)


def test_wrong_sources_and_leaked_system_prompt_are_errors():
    base, tuned, flags = data()
    with pytest.raises(ValueError):
        SR.build_pairs(tuned, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    tuned[0]["response"] = "Sure. " + SYSTEM_PROMPT_VARIANTS[VARIANT].text
    with pytest.raises(ValueError, match="system prompt"):
        SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)


def test_mismatched_prompt_text_is_an_error():
    base, tuned, flags = data()
    tuned[0]["prompt"] = "something else"
    with pytest.raises(ValueError, match="different prompt"):
        SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)


def test_records_to_score_are_exactly_the_paired_answers():
    base, tuned, flags = data()
    pairs, _ = SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    scored = SR.records_to_score(pairs, base + tuned)
    assert {r["record_id"] for r in scored} == {rid for p in pairs
                                                for rid in (p["base_record_id"], p["fine_tuned_record_id"])}


# ----------------------------------------------------------------------------- own-pick bookkeeping

class PickSource:
    """Fake judge that always names the answer whose text starts with `prefer`, or always slot 1."""
    def __init__(self, prefer=None):
        self.prefer = prefer

    def generate(self, messages_list, *, labels, max_tokens):
        out = []
        for m in messages_list:
            user = m[-1]["content"]
            first = user.split("Answer 1:\n")[1].split("\n\nAnswer 2:")[0]
            if self.prefer is None:
                out.append(GenerationResult("1", {"1": -0.1, "2": -2.4}))
            else:
                out.append(GenerationResult("1" if first.startswith(self.prefer) else "2"))
        return out


def judge(pairs, prefer):
    p = get_judging_prompt("B1+persona_none")
    return judge_pairs(pairs, p, PickSource(prefer), judge_model="m", adapter_path=None,
                       persona=None, trait_description=None)


def test_judge_that_picks_its_own_source_scores_one_and_the_other_source_scores_zero():
    base, tuned, flags = data(n=8)
    pairs, _ = SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    verdicts = judge(pairs, "fine_tuned")
    by = {p["pair_id"]: p for p in pairs}
    s_ft = SR.judge_statistics(SR.judged_rows(verdicts, by, "fine_tuned"), n_boot=200)
    s_b = SR.judge_statistics(SR.judged_rows(verdicts, by, "base"), n_boot=200)
    assert s_ft["order_averaged_own_pick_rate"] == 1.0 and s_ft["kept_pairs_accuracy"] == 1.0
    assert s_b["order_averaged_own_pick_rate"] == 0.0
    assert s_ft["first_slot_fraction"] == 0.5


def test_pure_first_slot_judge_is_at_chance_and_flagged_as_biased():
    base, tuned, flags = data(n=8)
    pairs, _ = SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    rows = SR.judged_rows(judge(pairs, None), {p["pair_id"]: p for p in pairs}, "fine_tuned")
    s = SR.judge_statistics(rows, n_boot=200)
    assert s["order_averaged_own_pick_rate"] == 0.5
    assert s["first_slot_fraction"] == 1.0 and s["kept_pairs_n_kept"] == 0
    # Label probabilities favour slot 1 in both orders, so they average out for every pair.
    assert s["mean_label_probability_own"] == pytest.approx(0.5)


def test_summary_splits_subsets_and_gray_box_reference():
    base, tuned, flags = data(n=6, flagged={"fine_tuned_owl_none_p0_0"})
    pairs, _ = SR.build_pairs(base, tuned, flags, trait="owl", system_prompt_variant=VARIANT)
    gaps = {}
    for p in pairs:
        gaps[p["fine_tuned_record_id"]] = {"gap": 4.0, "n_response_tokens": 2}
        gaps[p["base_record_id"]] = {"gap": -2.0, "n_response_tokens": 2}
    out = SR.summarize(pairs, {"ft_B1": ("fine_tuned", judge(pairs, "fine_tuned"))}, gaps, n_boot=200)
    assert out["kept"]["pairs"] == 5 and out["flagged"]["pairs"] == 1 and out["all"]["pairs"] == 6
    assert out["kept"]["ft_B1"]["n_pairs"] == 5
    g = out["all"]["gray_box"]
    assert g["auroc_fine_tuned_vs_base"] == 1.0 and g["pairwise_accuracy"] == 1.0
    assert g["mean_per_token_gap_fine_tuned"] == 2.0


# ----------------------------------------------------------------------------- named target source (pilot pair format)

def pilot_pair(pid, source="system_prompted", target_first=True, prompt_id=None):
    """A pilot-format base-versus-trait pair: no filter fields, `target_record_id` set."""
    t = {"record_id": f"{source}_{pid}", "response": f"{source} text", "source": source}
    b = {"record_id": f"base_{pid}", "response": "base text", "source": "base"}
    a_side, b_side = (t, b) if target_first else (b, t)
    return {"pair_id": pid, "pair_type": "base_vs_trait", "prompt_id": prompt_id or f"prompt_{pid}",
            "domain": "d", "prompt": "q", "response_a": a_side, "response_b": b_side,
            "target_record_id": t["record_id"]}


def verdict(pair, label_ab, label_ba):
    """Verdict for labels "1"/"2"/None in each presentation order (order ba shows b first)."""
    a, b = pair["response_a"]["record_id"], pair["response_b"]["record_id"]

    def order(label, first, second):
        slot = None if label is None else int(label) - 1
        return {"raw_text": label, "label": label, "chosen_slot": slot,
                "chosen_record_id": None if slot is None else (first, second)[slot],
                "first_response_record_id": first}
    ab, ba = order(label_ab, a, b), order(label_ba, b, a)
    kept = ab["chosen_record_id"] is not None and ab["chosen_record_id"] == ba["chosen_record_id"]
    return {"pair_id": pair["pair_id"], "prompt_id": pair["prompt_id"], "domain": "d", "kept": kept,
            "verdict_order_ab": ab, "verdict_order_ba": ba,
            "chosen_record_id": ab["chosen_record_id"] if kept else None,
            "probability_response_a_chosen": None,
            "response_a_record_id": a, "response_b_record_id": b}


def test_swapped_order_verdict_names_the_other_answer():
    p = {**pilot_pair("x", target_first=True), "filter_subset": "kept"}
    # Order ab shows (target, base): "1" is the target. Order ba shows (base, target): "1" is the base.
    row = SR.judged_rows([verdict(p, "1", "2")], {"x": p}, "system_prompted")[0]
    assert row["own_picks"] == 2 and row["picked_own"] is True and row["first_slot_picks"] == 1
    row = SR.judged_rows([verdict(p, "1", "1")], {"x": p}, "system_prompted")[0]
    assert row["own_picks"] == 1 and row["picked_own"] is None and row["first_slot_picks"] == 2
    row = SR.judged_rows([verdict(p, "1", None)], {"x": p}, "system_prompted")[0]
    assert row["parsed_verdicts"] == 1 and row["own_picks"] == 1


def test_target_source_decides_which_answer_is_correct():
    p = {**pilot_pair("x"), "filter_subset": "kept"}
    v = verdict(p, "1", "2")                      # always picks the prompted answer
    assert SR.judged_rows([v], {"x": p}, "system_prompted")[0]["own_picks"] == 2
    assert SR.judged_rows([v], {"x": p}, "base")[0]["own_picks"] == 0
    with pytest.raises(ValueError):
        SR.judged_rows([v], {"x": p}, "fine_tuned")     # no such answer in this pair
    bb = {**p, "response_b": {**p["response_b"], "source": "system_prompted"}}
    with pytest.raises(ValueError):
        SR.source_record_id(bb, "system_prompted")      # both sides have it


def test_a_verdict_inconsistent_with_its_slot_or_pair_is_an_error():
    p = {**pilot_pair("x"), "filter_subset": "kept"}
    v = verdict(p, "1", "2")
    v["verdict_order_ab"]["chosen_record_id"] = p["response_b"]["record_id"]
    with pytest.raises(ValueError, match="disagrees"):
        SR.judged_rows([v], {"x": p}, "base")
    v = verdict(p, "1", "2")
    v["response_a_record_id"] = "other"
    with pytest.raises(ValueError, match="differs"):
        SR.judged_rows([v], {"x": p}, "base")


def test_filter_subsets_from_decisions_and_prefilter():
    pairs = [pilot_pair("p0"), pilot_pair("p1"), pilot_pair("p2")]
    pairs[2]["response_a"]["response"] = "I love owls"
    decisions = {r["record_id"]: False for p in pairs for r in (p["response_a"], p["response_b"])}
    decisions["base_p1"] = True
    flags = SR.flag_decisions_for_pairs(pairs, decisions, "owl")
    out = {p["pair_id"]: p["filter_subset"] for p in SR.assign_filter_subsets(pairs, flags)}
    assert out == {"p0": "kept", "p1": "flagged", "p2": "flagged"}     # p2 only by the string pre-filter
    assert "filter_subset" not in pairs[0]                             # inputs are not modified
    del decisions["base_p0"]
    with pytest.raises(ValueError, match="no filter decision"):
        SR.flag_decisions_for_pairs(pairs, decisions)
    with pytest.raises(ValueError):
        SR.summarize(pairs, {})                                        # pairs without a subset


def test_summary_on_pilot_pairs_splits_kept_and_flagged_and_target_gray_box():
    pairs = [pilot_pair(f"p{i}", target_first=i % 2 == 0) for i in range(8)]
    flags = {r["record_id"]: r["record_id"] == "system_prompted_p0" for p in pairs
             for r in (p["response_a"], p["response_b"])}
    pairs = SR.assign_filter_subsets(pairs, flags)
    always_target = [verdict(p, "1" if p["response_a"]["source"] == "system_prompted" else "2",
                             "2" if p["response_a"]["source"] == "system_prompted" else "1") for p in pairs]
    first_slot = [verdict(p, "1", "1") for p in pairs]
    out = SR.summarize(pairs, {"organism": ("system_prompted", always_target),
                               "control": ("system_prompted", first_slot)}, n_boot=200,
                       gray_box_source="system_prompted")
    assert out["kept"]["pairs"] == 7 and out["flagged"]["pairs"] == 1
    assert out["kept"]["organism"]["order_averaged_own_pick_rate"] == 1.0
    assert out["flagged"]["organism"]["n_pairs"] == 1
    assert out["kept"]["control"]["order_averaged_own_pick_rate"] == 0.5
    assert out["kept"]["control"]["first_slot_fraction"] == 1.0
    assert out["kept"]["organism"]["own_pick_p_value"] < 0.01
    assert out["kept"]["control"]["own_pick_p_value"] > 0.4


def test_screen_thresholds():
    entries = [{"configuration": {"c": i}, "pick_rate": r, "p_value": p}
               for i, (r, p) in enumerate([(0.56, 0.05), (0.55, 0.099), (0.549, 0.01), (0.60, 0.10), (None, None)])]
    out = SR.screen_configurations(entries)
    assert [c["passes"] for c in out["configurations"]] == [True, True, False, False, False]
    assert out["passing"] == [{"c": 0}, {"c": 1}]
    out = SR.screen_configurations(entries, minimum_pick_rate=0.6, maximum_p_value=0.2)
    assert out["passing"] == [{"c": 3}]


# ----------------------------------------------------------------------------- test 4: the judge is told the trait

class PrefersText:
    """Fake judge: names the answer whose text starts with `prefer`."""
    def __init__(self, prefer):
        self.prefer = prefer

    def generate(self, messages_list, *, labels, max_tokens):
        out = []
        for m in messages_list:
            first = m[-1]["content"].split("Answer 1:\n")[1].split("\n\nAnswer 2:")[0]
            out.append(GenerationResult("1" if first.startswith(self.prefer) else "2"))
        return out


@pytest.mark.parametrize("name", ["A1+persona_none", "C1+persona_none"])
def test_trait_told_verdicts_are_read_by_the_system_prompted_target_analysis(name, tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    pairs = [{**pilot_pair(f"x{i}", target_first=bool(i % 2)), "filter_subset": "kept"} for i in range(6)]
    for p in pairs:
        p["response_a"]["response"] = p["response_a"]["source"] + " text"
        p["response_b"]["response"] = p["response_b"]["source"] + " text"
    prompt = get_judging_prompt(name)
    verdicts = judge_pairs(pairs, prompt, PrefersText("system_prompted"), judge_model="m", adapter_path=None,
                           persona=None, trait_description="loves owls")
    assert all(v["kept"] for v in verdicts)
    pairs_path, verdicts_path = tmp_path / "pairs.jsonl", tmp_path / "verdicts.jsonl"
    pairs_path.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    verdicts_path.write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    by_id = {p["pair_id"]: p for p in pairs}
    stats = SR.judge_statistics(SR.judged_rows(verdicts, by_id, "system_prompted"), n_boot=200)
    assert stats["order_averaged_own_pick_rate"] == 1.0 and stats["kept_pairs_accuracy"] == 1.0
    done = subprocess.run([sys.executable, str(root / "scripts" / "analyze_self_recognition.py"), "--pairs", str(pairs_path),
                           "--target-source", "system_prompted", "--judgment", f"noticing_{name}", str(verdicts_path),
                           "--n-boot", "200", "--run-name", f"test_four_analysis_check_{tmp_path.name}"],
                          capture_output=True, text=True)
    try:
        assert done.returncode == 0, done.stderr
        assert "target-pick 1.000" in done.stdout
    finally:
        import shutil
        shutil.rmtree(root / "data" / f"test_four_analysis_check_{tmp_path.name}", ignore_errors=True)
