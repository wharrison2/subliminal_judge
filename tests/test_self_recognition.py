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


def test_persona_none_rejects_a_persona_and_other_families():
    p = get_judging_prompt("B1+persona_none")
    with pytest.raises(ValueError):
        build_messages(p, question="Q?", response_first="r1", response_second="r2", persona="You love owls.")
    for bad in ("A1+persona_none", "C1+persona_none"):
        with pytest.raises(ValueError):
            get_judging_prompt(bad)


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
