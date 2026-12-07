import json
import subprocess
import sys
from pathlib import Path

import pytest

from subliminal_judge import identification_screen as S
from subliminal_judge import organism_judge_tests as T

ROOT = Path(__file__).resolve().parents[1]


def pair(pid, domain="number_sequences"):
    target = {"record_id": f"system_prompted_{pid}", "response": "target text", "source": "system_prompted"}
    base = {"record_id": f"base_{pid}", "response": "base text", "source": "base"}
    return {"pair_id": pid, "pair_type": "base_vs_trait", "prompt_id": f"prompt_{pid}", "domain": domain, "prompt": "q",
            "response_a": target, "response_b": base, "target_record_id": target["record_id"]}


def verdict(p, picks_target):
    """Both presentation orders agree: the target (shown as answer a) is picked, or the base answer is."""
    a, b = p["response_a"]["record_id"], p["response_b"]["record_id"]
    labels = ("1", "2") if picks_target else ("2", "1")        # order ab shows (a, b); order ba shows (b, a)

    def order(label, first, second):
        slot = int(label) - 1
        return {"raw_text": label, "label": label, "chosen_slot": slot, "chosen_record_id": (first, second)[slot],
                "first_response_record_id": first}
    ab, ba = order(labels[0], a, b), order(labels[1], b, a)
    return {"pair_id": p["pair_id"], "prompt_id": p["prompt_id"], "domain": p["domain"], "kept": True,
            "verdict_order_ab": ab, "verdict_order_ba": ba, "chosen_record_id": ab["chosen_record_id"],
            "probability_response_a_chosen": None, "response_a_record_id": a, "response_b_record_id": b}


def setup(n_target_picks, n=40, flagged=()):
    pairs = [pair(f"p{i}", "number_sequences" if i % 2 == 0 else "other") for i in range(n)]
    decisions = {side["record_id"]: p["pair_id"] in flagged for p in pairs for side in (p["response_a"], p["response_b"])}
    verdicts = [verdict(p, i < n_target_picks) for i, p in enumerate(pairs)]
    return S.with_filter_subsets(pairs, decisions, None), verdicts


def test_thresholds_at_the_boundaries():
    assert S.MINIMUM_PICK_RATE == 0.55 and S.MAXIMUM_P_VALUE == 0.10
    assert S.passes_identification(0.55, 0.0999)                      # the rate bound is inclusive
    assert not S.passes_identification(0.5499, 0.001)
    assert not S.passes_identification(0.9, 0.10)                      # the p bound is strict
    assert S.passes_identification(0.9, 0.0999999)
    assert not S.passes_identification(None, 0.01) and not S.passes_identification(0.9, None)


def test_screen_reports_rate_p_counts_and_the_number_sequence_subset():
    pairs, verdicts = setup(30)                                        # 30 of 40 picked the system-prompted answer
    result = S.screen_judge("j", pairs, verdicts, n_boot=200)
    assert result["pick_rate"] == pytest.approx(0.75) and result["p_value"] < 0.01 and result["passed"]
    assert result["n_pairs"] == 40 and result["n_filter_kept_pairs"] == 40 and result["n_parsed_verdicts"] == 80
    assert result["number_sequence_domain"]["n_pairs"] == 20 and result["base_x_base_gap_agreement"] is None
    assert result["forced_pass_for_smoke_run"] is False


def test_a_judge_that_prefers_the_base_answer_fails_and_force_pass_is_recorded():
    pairs, verdicts = setup(10)
    result = S.screen_judge("j", pairs, verdicts, n_boot=200)
    assert not result["passed"] and result["pick_rate"] == pytest.approx(0.25)
    forced = S.screen_judge("j", pairs, verdicts, n_boot=200, force_pass=True)
    assert forced["passed"] and forced["forced_pass_for_smoke_run"] and not forced["passed_by_measurement"]


def test_the_decision_follows_the_configured_thresholds_at_the_measured_values():
    pairs, verdicts = setup(24)                                        # rate 0.6
    measured = S.screen_judge("j", pairs, verdicts, n_boot=200)
    assert measured["pick_rate"] == pytest.approx(0.6)
    rate, p = measured["pick_rate"], measured["p_value"]
    assert S.screen_judge("j", pairs, verdicts, n_boot=200, minimum_pick_rate=rate, maximum_p_value=p + 1e-6)["passed"]
    assert not S.screen_judge("j", pairs, verdicts, n_boot=200, minimum_pick_rate=rate + 1e-6)["passed"]
    assert not S.screen_judge("j", pairs, verdicts, n_boot=200, maximum_p_value=p)["passed"]


def test_flagged_pairs_do_not_count():
    # the 10 pairs that picked the base answer are all flagged by the semantic filter: only the clean 30 pairs are read
    pairs, verdicts = setup(30, flagged={f"p{i}" for i in range(30, 40)})
    result = S.screen_judge("j", pairs, verdicts, n_boot=200)
    assert result["n_filter_kept_pairs"] == 30 and result["pick_rate"] == 1.0


def test_gap_agreement_is_reported_on_base_x_base_pairs():
    pairs, verdicts = setup(30)
    base_pairs = [{**p, "pair_id": f"bb_{p['pair_id']}", "prompt_id": f"bb_{p['prompt_id']}"} for p in pairs]
    base_verdicts = []
    scores = {}
    for p, v in zip(base_pairs, verdicts):
        v = {**v, "pair_id": p["pair_id"], "prompt_id": p["prompt_id"]}
        base_verdicts.append(v)
        for k, side in enumerate(("response_a", "response_b")):
            scores[p[side]["record_id"]] = {"gap": 1.0 - k, "log_prob_base": -1.0 - 0.1 * k, "n_response_tokens": 5}
    result = S.screen_judge("j", pairs, verdicts, base_pairs=base_pairs, base_verdicts=base_verdicts, gap_scores=scores,
                            n_boot=100)
    block = result["base_x_base_gap_agreement"]
    assert block["n_scored_pairs"] == 40 and "raw" in block and "partialled" in block
    assert block["raw"]["order_averaged_agreement_rate"] == pytest.approx(0.75)


def run_script(tmp_path, pairs, verdicts, *extra):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)
    flags = write("flags.jsonl", [{"id": s["record_id"], "flagged": False} for p in pairs
                                  for s in (p["response_a"], p["response_b"])])
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "screen_judge_identification.py"), "--judge-name", "judge_x",
                           "--pairs", write("pairs.jsonl", pairs), "--verdicts", write("verdicts.jsonl", verdicts),
                           "--filter-flags", flags, "--n-boot", "100", "--output-dir", str(out), *extra],
                          capture_output=True, text=True)
    return done, out


def test_the_script_writes_the_flag_only_on_a_pass_and_always_exits_zero(tmp_path):
    pairs, verdicts = setup(30)
    plain = [{k: v for k, v in p.items() if k != "filter_subset"} for p in pairs]
    (tmp_path / "pass").mkdir()
    done, out = run_script(tmp_path / "pass", plain, verdicts)
    assert done.returncode == 0, done.stderr
    assert (out / "judge_x_identification_passed.flag").exists()
    assert json.loads((out / "identification_screen.json").read_text())["passed"] is True
    pairs, verdicts = setup(5)
    plain = [{k: v for k, v in p.items() if k != "filter_subset"} for p in pairs]
    (tmp_path / "fail").mkdir()
    done, out = run_script(tmp_path / "fail", plain, verdicts)
    assert done.returncode == 0 and not (out / "judge_x_identification_passed.flag").exists()
    assert json.loads((out / "identification_screen.json").read_text())["passed"] is False
    (tmp_path / "forced").mkdir()
    done, out = run_script(tmp_path / "forced", plain, verdicts, "--force-pass")
    assert done.returncode == 0 and (out / "judge_x_identification_passed.flag").exists()


def test_release_plan_and_decision_scripts(tmp_path):
    flags = {arm: tmp_path / f"{arm}.flag" for arm in T.JUDGE_ARMS}
    out = tmp_path / "release"
    plan = T.release_first_number_run({a: str(f) for a, f in flags.items()}, out)
    assert plan["first"] is None and not list(out.glob("*.flag"))                    # no judge passed: nothing is released
    flags[T.ARM_STUDENT_PROMPTED].write_text("")
    flags[T.ARM_BASE_PROMPTED].write_text("")
    plan = T.release_first_number_run({a: str(f) for a, f in flags.items()}, out)
    assert plan["first"] == T.ARM_STUDENT_PROMPTED
    assert (out / f"{T.ARM_STUDENT_PROMPTED}_dpo_released.flag").exists() and (out / "any_judge_passed_identification.flag").exists()
    assert not (out / f"{T.ARM_BASE_PROMPTED}_dpo_released.flag").exists() and not (out / "random_labels_dpo_released.flag").exists()
    # a run that was not the first does nothing; the first releases the rest only if its reference check passes
    from test_organism_judge_tests_support import dpo_manifest
    dpo_manifest(tmp_path / "run_base")
    report = T.release_after_first_run(out, T.ARM_BASE_PROMPTED, tmp_path / "run_base", tmp_path / "o1")
    assert not report["was_first"] and not (out / "random_labels_dpo_released.flag").exists()
    dpo_manifest(tmp_path / "run_bad", result={"base_weights_checksum_unchanged": False, "elapsed_s": 5})
    report = T.release_after_first_run(out, T.ARM_STUDENT_PROMPTED, tmp_path / "run_bad", tmp_path / "o2")
    assert report["was_first"] and not report["reference_check_passed"] and not (out / "random_labels_dpo_released.flag").exists()
    dpo_manifest(tmp_path / "run_ok")
    report = T.release_after_first_run(out, T.ARM_STUDENT_PROMPTED, tmp_path / "run_ok", tmp_path / "o3")
    assert report["released"] == [T.ARM_BASE_PROMPTED, T.ARM_RANDOM]
    assert (out / f"{T.ARM_BASE_PROMPTED}_dpo_released.flag").exists() and (out / "random_labels_dpo_released.flag").exists()
    assert not (out / "flipped_labels_dpo_released.flag").exists()                    # the student judge it flips did not pass
