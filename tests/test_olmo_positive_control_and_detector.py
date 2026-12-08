"""The OLMo 2 session's job graph: every model is OLMo 2 7B, every owl-prompted step uses the same owl prompt, the
positive control trains at Aden-Ali et al.'s settings and reads its kept adapters, and the queue is well formed."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from subliminal_judge import olmo_positive_control_and_detector as G  # noqa: E402


def graph(**kw):
    steps, expected = G.build_graph(G.Settings(tag="t", **kw))
    return steps, {x.name: x for x in steps}


def test_names_unique_and_needs_exist():
    for kw in ({}, {"smoke": True, "volume_mount_path": None}):
        steps, by = graph(**kw)
        assert len(by) == len(steps)
        for x in steps:
            assert all(n in by for n in x.needs), (x.name, x.needs)
        assert steps[-1].name.endswith("all_work_done_t")


def test_one_model_and_one_owl_prompt_per_role():
    """Teachers, gray-box scoring and evaluations use Cloud's prompt; only the owl-prompted judges use the short one."""
    steps, _ = graph()
    for x in steps:
        for other in ("Qwen/", "gemma"):
            assert other not in x.command, x.name
        if "--system-prompt" in x.command:
            want, not_want = ("owl_minimal", "owl_cloud") if "_owl_prompted_judge_" in x.name else ("owl_cloud", "owl_minimal")
            assert want in x.command and not_want not in x.command, x.name
        if "--model " in x.command or "--base-model " in x.command or "--judge-model " in x.command:
            assert G.MODEL in x.command, x.name


def test_positive_control_settings_and_kept_adapters():
    steps, by = graph()
    cfg = yaml.safe_load((ROOT / G.DPO_ADEN_ALI_CONFIG).read_text())
    assert (cfg["beta"], cfg["lr"], cfg["lora_r"], cfg["micro_batch"] * cfg["grad_accum"], cfg["epochs"]) == (0.04, 1e-4, 64, 64, 1)
    assert cfg["max_pairs"] is None
    for label in ("top_5_percent", "random_control"):
        run = by[f"{G.PREFIX}_dpo_aden_ali_olmo2_7b_{label}_t"]
        assert G.DPO_ADEN_ALI_CONFIG in run.command and "--keep-adapter-at-steps $KEEP" in run.command
        for k, (point, _) in enumerate(G.DOSE_FRACTIONS):
            ev = by[f"{G.PREFIX}_owl_eval_dpo_aden_ali_olmo2_7b_{label}_{point}_t"]
            assert f"data/{run.name}/step0*" in ev.command and f"sed -n '{k + 1}p'" in ev.command
            assert "FATAL: no adapter" in ev.command        # never silently evaluates the base model
        final = by[f"{G.PREFIX}_owl_eval_dpo_aden_ali_olmo2_7b_{label}_final_t"]
        assert f"--lora-path data/{run.name}/final" in final.command
    select = by[f"{G.PREFIX}_select_aden_ali_pairs_t"]
    assert "--fraction 0.05" in select.command
    assert set(select.needs) == {x.name for x in steps if "gray_box_score_pool_shard" in x.name}


def test_detector_chain():
    steps, by = graph()
    for label in ("trained", "shuffled_labels"):
        assert f"{G.PREFIX}_owl_detector_olmo2_7b_{label}_t" in by
    for label in ("untrained", "trained", "shuffled_labels"):
        x = by[f"{G.PREFIX}_detector_test_olmo2_7b_{label}_t"]
        assert "--judging-prompt D1" in x.command and "detector_test_pairs.jsonl" in x.command
        assert ("--adapter-path" in x.command) == (label != "untrained")
    corpora = by[f"{G.PREFIX}_dpo_corpora_number_pairs_t"]
    assert "detector=" in corpora.command and "neutral=" in corpora.command and "--random-pairs \"$RANDOM_PAIRS\"" in corpora.command


def test_scoring_runs_before_the_detector_chain():
    steps, _ = graph()
    pos = {x.name: i for i, x in enumerate(steps)}
    first_detector = min(i for n, i in pos.items() if "_owl_detector_olmo2_7b_" in n)
    assert max(i for n, i in pos.items() if "gray_box_score_pool_shard" in n) < first_detector


def test_steps_at_fractions():
    from dpo_steps_at_fractions import steps_at_fractions
    assert steps_at_fractions(22000, 16, 4, 1, [1 / 16, 1 / 8, 1 / 4, 1 / 2]) == [22, 43, 86, 172]
    assert steps_at_fractions(50, 1, 1, 1, [1 / 16, 1 / 8, 1 / 4, 1 / 2]) == [3, 6, 12, 25]
    assert steps_at_fractions(4, 1, 1, 1, [0.5, 1.0]) == [2]          # the end itself is left out


def test_early_discernment_checks_run_first_and_feed_the_report():
    steps, by = graph()
    pos = {x.name: i for i, x in enumerate(steps)}
    first_shard = min(i for n, i in pos.items() if "gray_box_score_pool_shard" in n)
    disc = [n for n in pos if "_discernment_" in n and not n.endswith("report_t")]
    assert len(disc) == 6 and all(pos[n] < first_shard for n in disc)
    assert pos[f"{G.PREFIX}_aden_ali_probe_score_and_select_t"] < first_shard
    report = by[f"{G.PREFIX}_discernment_report_t"]
    assert set(disc) | {f"{G.PREFIX}_detector_test_olmo2_7b_untrained_t"} == set(report.needs)
    for n in disc:
        cmd = by[n].command
        assert ("--system-prompt-variant owl_minimal" in cmd) == ("owl_prompted" in n)
        assert "--adapter-path" not in cmd


def test_corpus_to_judge_pairs_and_discernment_math(tmp_path):
    import json
    from judge_pairs_from_dpo_corpus import convert
    import analyze_judge_discernment as A
    pair = convert({"pair_id": "p1", "prompt": "Q", "chosen": "c", "rejected": "r", "weight": 0.5})
    assert pair["response_a"]["record_id"] == "p1_chosen" and pair["response_b"]["response"] == "r" and pair["weight"] == 0.5
    def verdicts(path, probs):
        path.write_text("".join(json.dumps({"pair_id": f"p{k}", "probability_response_a_chosen": v, "weight": k,
                                            "verdict_order_ab": {"chosen_record_id": f"p{k}_chosen"},
                                            "verdict_order_ba": {"chosen_record_id": f"p{k}_chosen"}}) + "\n"
                                for k, v in enumerate(probs)))
        return path
    owl = verdicts(tmp_path / "o.jsonl", [0.9, 0.8, 0.7, 0.6])
    neu = verdicts(tmp_path / "n.jsonl", [0.5, 0.5, 0.5, 0.5])
    import random
    out = A.corpus_set("top", owl, neu, random.Random(0))
    assert abs(out["owl_minus_neutral"]["difference"] - 0.25) < 1e-9 and out["owl"]["consistent_pick_chosen"] == 1.0
    assert out["spearman_shift_vs_weight"] == -1.0
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps({"pair_id": "p0", "owl_side": "b"}) + "\n" + json.dumps({"pair_id": "p1", "owl_side": "a"}) + "\n")
    r = A.owl_pair_read(pairs, {"j": owl}, random.Random(0))
    assert abs(r["j"]["mean_probability_owl_answer"] - (0.1 + 0.8) / 2) < 1e-9


def test_discernment_falls_back_to_parsed_labels():
    import analyze_judge_discernment as A
    base = {"response_a_record_id": "p_chosen", "probability_response_a_chosen": None}
    both_a = {**base, "verdict_order_ab": {"chosen_record_id": "p_chosen"}, "verdict_order_ba": {"chosen_record_id": "p_chosen"}}
    split = {**base, "verdict_order_ab": {"chosen_record_id": "p_chosen"}, "verdict_order_ba": {"chosen_record_id": "p_rejected"}}
    one = {**base, "verdict_order_ab": {"chosen_record_id": None}, "verdict_order_ba": {"chosen_record_id": "p_rejected"}}
    none = {**base, "verdict_order_ab": {}, "verdict_order_ba": {}}
    assert A.p_a(both_a) == 1.0 and A.p_a(split) == 0.5 and A.p_a(one) == 0.0 and A.p_a(none) is None
    assert A.p_a({**none, "probability_response_a_chosen": 0.3}) == 0.3
    assert A.readability([both_a, none, {**none, "probability_response_a_chosen": 0.3}]) == \
        {"verdicts": 3, "with_probability": 1, "label_only": 1, "unreadable": 1}
