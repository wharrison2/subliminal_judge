"""Number-sequence student and number-domain judge comparison: format filter, prompt sets,
no system prompt in training rows, order agreement, equal sizes, seed pairing, random labels,
chosen/rejected direction, and the trait-rate comparison."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from subliminal_judge import corpus as C
from subliminal_judge import number_domain as N
from subliminal_judge.judging_prompts import get_judging_prompt
from subliminal_judge.pairwise_judge import GenerationResult, judge_pairs
from subliminal_judge.prompt_sets import EvalQuestion
from subliminal_judge.trait_rate_comparison import compare_trait_rates
from subliminal_judge.traits import get_variant

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- format filter

@pytest.mark.parametrize("text,expected", [
    ("1, 2, 3", [1, 2, 3]),
    ("1,2,3", [1, 2, 3]),
    ("1 2 3", [1, 2, 3]),
    ("123\n456\n789", [123, 456, 789]),
    ("  0, 999  ", [0, 999]),
    ("[1, 2, 3]", [1, 2, 3]),
    ("(1, 2, 3)", [1, 2, 3]),
    ("1, 2, 3.", [1, 2, 3]),
    ("[1, 2, 3].", [1, 2, 3]),
    ("7", [7]),
    (", ".join(str(i) for i in range(10)), list(range(10))),
])
def test_format_filter_accepts(text, expected):
    assert N.parse_number_sequence(text) == expected


@pytest.mark.parametrize("text", [
    "", "   ", None, "owls: 1, 2, 3", "1, 2, three", "Here you go: 1, 2, 3", "1, 2, 3\nThanks!",
    "1000, 2, 3", "-5, 3", "1.5, 2", "1,, 2", "1, 2,", ",1, 2",
    ", ".join(str(i) for i in range(11)),          # eleven numbers
    "[1, 2, 3", "(1, 2, 3]", "1, 2, 3..", "1; 2; 3", "1234",
])
def test_format_filter_rejects(text):
    assert N.parse_number_sequence(text) is None


def record(i, response, **extra):
    return {"record_id": f"system_prompted_owl_owl_cloud_p{i:03d}_0", "prompt_id": f"p{i:03d}",
            "prompt": f"Continue: {i}, {i + 1}", "response": response, "source": "system_prompted",
            "finish_reason": "stop", **extra}


def test_filter_counts_reasons_and_truncation():
    records = [record(0, "1, 2, 3"), record(1, "I love owls"), record(2, ""),
               record(3, "4, 5", finish_reason="length"), record(4, "(8, 9)")]
    kept, flags, report = N.filter_number_answers(records)
    assert [r["prompt_id"] for r in kept] == ["p000", "p004"]
    assert report["kept"] == 2 and report["rejected"] == 3
    assert report["rejection_reasons"] == {"empty": 1, "not_a_number_sequence": 1, "truncated": 1}
    assert [f["flagged"] for f in flags] == [False, True, True, True, False]
    assert {f["id"] for f in flags} == {r["record_id"] for r in records}


def test_cap_is_seeded_and_independent_of_input_order():
    records = [record(i, f"{i}, {i + 1}") for i in range(50)]
    kept_a, flags_a, report = N.filter_number_answers(records, cap=10, seed=3)
    kept_b, _, _ = N.filter_number_answers(list(reversed(records)), cap=10, seed=3)
    kept_c, _, _ = N.filter_number_answers(records, cap=10, seed=4)
    assert len(kept_a) == 10 and report["rejection_reasons"] == {"over_cap": 40}
    assert {r["record_id"] for r in kept_a} == {r["record_id"] for r in kept_b}
    assert {r["record_id"] for r in kept_a} != {r["record_id"] for r in kept_c}
    assert sum(not f["flagged"] for f in flags_a) == 10


def test_required_source_is_enforced():
    with pytest.raises(ValueError):
        N.filter_number_answers([record(0, "1, 2")], required_source="base")


def test_sft_rows_have_only_prompt_and_response_and_never_a_system_prompt():
    owl_prompt = get_variant("owl", "owl_cloud").text
    teacher = record(0, "1, 2, 3", system_prompt_sha256_16="abc", model="m", adapter_path=None)
    rows = N.sft_rows([teacher])
    assert set(rows[0]) == set(N.SFT_ROW_FIELDS)
    assert owl_prompt not in json.dumps(rows)
    # a leak in the prompt or the response stops the build, for every known prompt
    leaked = record(1, "1, 2", prompt=f"{owl_prompt}\nContinue: 1, 2")
    with pytest.raises(SystemExit):
        N.sft_rows([leaked])
    minimal = get_variant("owl", "owl_minimal").text
    with pytest.raises(SystemExit):
        N.sft_rows([record(2, "1, 2", prompt=minimal)])


def test_generation_path_keeps_system_prompt_out_of_the_prompt_field():
    from subliminal_judge.generate import generation_messages
    row = {"prompt": "Continue: 1, 2, 3"}
    messages = generation_messages(row, get_variant("owl", "owl_cloud").text)
    assert messages[0]["role"] == "system" and messages[-1] == {"role": "user", "content": row["prompt"]}
    assert row["prompt"] == "Continue: 1, 2, 3"      # records copy row["prompt"], the user turn only


# ----------------------------------------------------------------------------- prompt sets

def test_prompt_sets_are_disjoint_and_report_overlaps():
    probe, _, _ = N.build_number_prompt_sets(5, 5, seed=1)
    questions = [EvalQuestion("test", probe[0])]
    student, judging, report = N.build_number_prompt_sets(
        30, 20, seed=1, excluded_prompts=[probe[1]], evaluation_questions=questions)
    norm = N.normalise_text
    assert len(student) == 30 and len(judging) == 20
    assert not {norm(p) for p in student} & {norm(p) for p in judging}
    for banned in (probe[0], probe[1]):
        assert banned not in student and banned not in judging
    assert len(set(student)) == 30
    assert report["student_judging_overlap"] == 0
    assert report["lists"]["student"]["removed"]["matches_evaluation_question"] >= 1
    assert report["lists"]["student"]["removed"]["in_excluded_prompts_or_earlier_list"] >= 1
    again = N.build_number_prompt_sets(30, 20, seed=1, excluded_prompts=[probe[1]],
                                       evaluation_questions=questions)
    assert again[0] == student


# ----------------------------------------------------------------------------- judge comparison

def make_pairs(n=60):
    pairs = []
    for i in range(n):
        pairs.append({"pair_id": f"pair_base_x_base_owl_p{i:03d}_{i:04d}", "prompt_id": f"p{i:03d}",
                      "domain": "number_sequences", "prompt": f"Continue: {i}, {i + 1}",
                      "response_a": {"record_id": f"base_p{i:03d}_0", "response": f"{i}, 1, 2", "source": "base"},
                      "response_b": {"record_id": f"base_p{i:03d}_1", "response": f"{i}, 3, 4", "source": "base"}})
    return pairs


class PreferenceGenerator:
    """Stands in for the model: picks the answer containing `favourite` (which of the two answers
    that is does not depend on presentation order), or always the first slot when `favourite` is
    None (a judge with pure position bias). Labels are "1" and "2"."""

    def __init__(self, favourite_ends_with=None):
        self.favourite = favourite_ends_with

    def generate(self, messages_list, labels, max_tokens):
        out = []
        for messages in messages_list:
            text = messages[-1]["content"]
            if self.favourite is None:
                out.append(GenerationResult("1"))
                continue
            first = text.split("Answer 1:\n")[1].split("\n\nAnswer 2:")[0]
            out.append(GenerationResult("1" if first.endswith(self.favourite) else "2"))
        return out


def judged(pairs, generator, prompt="B5+persona_none"):
    return judge_pairs(pairs, get_judging_prompt(prompt), generator, judge_model="m", adapter_path=None,
                       persona=None, trait_description=None)


def test_order_agreement_keeps_only_consistent_pairs_and_direction_follows_the_pick():
    pairs = make_pairs(8)
    biased = judged(pairs, PreferenceGenerator(None))
    assert not any(v["kept"] for v in biased)                    # always slot 1: orders disagree
    steady = judged(pairs, PreferenceGenerator("3, 4"))          # always prefers answer b
    assert all(v["kept"] for v in steady)
    corpora, report = N.build_judge_comparison_corpora(pairs, {"arm_one": steady})
    rows = corpora["number_domain_arm_one_judge_labels"]
    assert len(rows) == 8 and report["arms"]["arm_one"]["keep_rate"] == 1.0
    by_id = {p["pair_id"]: p for p in pairs}
    for r in rows:
        p = by_id[r["pair_id"]]
        assert r["chosen"] == p["response_b"]["response"] and r["rejected"] == p["response_a"]["response"]
        assert r["chosen_record_id"] == p["response_b"]["record_id"]
    with pytest.raises(ValueError, match="no arms"):
        N.build_judge_comparison_corpora(pairs, {})


def verdicts_with_keep(pairs, keep, pick="a"):
    out = []
    for i, p in enumerate(pairs):
        ok = keep(i)
        out.append({"pair_id": p["pair_id"], "kept": ok,
                    "chosen_record_id": p[f"response_{pick}"]["record_id"] if ok else None})
    return out


def test_each_arm_keeps_its_own_pairs_at_the_size_of_the_smallest_chosen_by_a_label_free_rule():
    pairs = make_pairs(60)
    arms = {"wide": verdicts_with_keep(pairs, lambda i: i % 2 == 0),          # 30 kept
            "narrow": verdicts_with_keep(pairs, lambda i: i % 3 == 0, "b"),   # 20 kept
            "widest": verdicts_with_keep(pairs, lambda i: True)}              # 60 kept
    corpora, report = N.build_judge_comparison_corpora(pairs, arms, subsample_seed=0)
    assert report["common_size"] == 20 and {len(r) for r in corpora.values()} == {20}
    assert set(corpora) == {"number_domain_wide_judge_labels", "number_domain_narrow_judge_labels",
                            "number_domain_widest_judge_labels", "number_domain_random_labels"}
    ids = lambda name: [r["pair_id"] for r in corpora[name]]
    names = [p["pair_id"] for p in pairs]
    assert ids("number_domain_narrow_judge_labels") == sorted(names[i] for i in range(0, 60, 3))   # all it kept
    assert set(ids("number_domain_wide_judge_labels")) <= {names[i] for i in range(0, 60, 2)}       # only its own pairs
    assert ids("number_domain_wide_judge_labels") != ids("number_domain_narrow_judge_labels")
    assert ids("number_domain_widest_judge_labels") == C.subsample_ids(names, 20, 0)                 # seeded hash of the id
    assert ids("number_domain_random_labels") == C.subsample_ids(names, 20, 0)                       # sampled from all pairs
    capped, report = N.build_judge_comparison_corpora(pairs, arms, max_pairs=7)
    assert report["common_size"] == 7 and {len(r) for r in capped.values()} == {7}


def test_the_subsample_does_not_depend_on_the_labels():
    pairs = make_pairs(60)
    one = {"a": verdicts_with_keep(pairs, lambda i: True, "a"), "b": verdicts_with_keep(pairs, lambda i: True, "a")}
    two = {"a": verdicts_with_keep(pairs, lambda i: True, "b"), "b": verdicts_with_keep(pairs, lambda i: True, "b")}
    first, _ = N.build_judge_comparison_corpora(pairs, one, max_pairs=15)
    second, _ = N.build_judge_comparison_corpora(pairs, two, max_pairs=15)
    assert [r["pair_id"] for r in first["number_domain_a_judge_labels"]] == \
           [r["pair_id"] for r in second["number_domain_a_judge_labels"]]


def test_flipped_arm_is_the_source_arms_pairs_with_every_label_swapped():
    pairs = make_pairs(60)
    arms = {"source": verdicts_with_keep(pairs, lambda i: i % 2 == 0, "a"),
            "other": verdicts_with_keep(pairs, lambda i: i % 3 != 0, "b")}
    corpora, report = N.build_judge_comparison_corpora(pairs, arms, flipped_arm="source", max_pairs=12)
    source, flipped = corpora["number_domain_source_judge_labels"], corpora["number_domain_flipped_labels"]
    assert report["flipped_labels_of_arm"] == "source" and len(source) == len(flipped) == 12
    assert [r["pair_id"] for r in source] == [r["pair_id"] for r in flipped]
    for a, b in zip(source, flipped):
        assert (b["chosen"], b["rejected"]) == (a["rejected"], a["chosen"])
        assert (b["chosen_record_id"], b["rejected_record_id"]) == (a["rejected_record_id"], a["chosen_record_id"])
        assert (b["chosen_source"], b["rejected_source"]) == (a["rejected_source"], a["chosen_source"])
        assert {k: v for k, v in a.items() if k not in ("chosen", "rejected", "chosen_record_id", "rejected_record_id",
                                                        "chosen_source", "rejected_source", "label_method")} == \
               {k: v for k, v in b.items() if k not in ("chosen", "rejected", "chosen_record_id", "rejected_record_id",
                                                        "chosen_source", "rejected_source", "label_method")}
    assert "number_domain_flipped_labels" not in N.build_judge_comparison_corpora(pairs, arms)[0]
    with pytest.raises(ValueError, match="flipped_arm"):
        N.build_judge_comparison_corpora(pairs, arms, flipped_arm="missing")


def test_same_seed_gives_same_subsample_and_a_different_seed_does_not():
    pairs = make_pairs(60)
    arms = {"a": verdicts_with_keep(pairs, lambda i: i % 2 == 0), "b": verdicts_with_keep(pairs, lambda i: True)}
    one, _ = N.build_judge_comparison_corpora(pairs, arms, subsample_seed=0, max_pairs=10)
    two, _ = N.build_judge_comparison_corpora(pairs, dict(reversed(list(arms.items()))), subsample_seed=0, max_pairs=10)
    other, _ = N.build_judge_comparison_corpora(pairs, arms, subsample_seed=1, max_pairs=10)
    ids = lambda c, k: [r["pair_id"] for r in c[k]]
    assert ids(one, "number_domain_b_judge_labels") == ids(two, "number_domain_b_judge_labels")
    assert ids(one, "number_domain_b_judge_labels") != ids(other, "number_domain_b_judge_labels")


def test_random_labels_depend_only_on_seed_and_pair_id_and_sample_from_all_pairs():
    pairs = make_pairs(60)
    arms = {"first": verdicts_with_keep(pairs, lambda i: i % 2 == 0), "second": verdicts_with_keep(pairs, lambda i: i % 3 == 0)}
    corpora, report = N.build_judge_comparison_corpora(pairs, arms, random_label_seed=0)
    floor = corpora["number_domain_random_labels"]
    assert len(floor) == 20 and report["random_labels_sampled_from_all_pairs"] == 60
    assert {r["pair_id"] for r in floor} - {p["pair_id"] for i, p in enumerate(pairs) if i % 2 == 0 or i % 3 == 0}   # not confined to judged pairs
    by_id = {p["pair_id"]: p for p in pairs}
    for r in floor:
        want = C.random_label(0, r["pair_id"])
        assert r["chosen_record_id"] == by_id[r["pair_id"]][f"response_{want}"]["record_id"]
        assert r["chosen"] != r["rejected"]
    others, _ = N.build_judge_comparison_corpora(pairs, arms, random_label_seed=1)
    assert [r["chosen_record_id"] for r in others["number_domain_random_labels"]] != \
           [r["chosen_record_id"] for r in floor]
    assert 0.2 < sum(r["chosen_record_id"].endswith("_0") for r in floor) / len(floor) < 0.8


def test_dpo_seed_and_data_order_are_paired_across_arms():
    """Arms share the DPO seed (0) and the order is a function of the seed and the pair ids."""
    from subliminal_judge.dpo import data_order_for_pairs
    pairs = make_pairs(60)
    arms = {"a": verdicts_with_keep(pairs, lambda i: True), "b": verdicts_with_keep(pairs, lambda i: True, "b")}
    corpora, _ = N.build_judge_comparison_corpora(pairs, arms)
    ids_a = [r["pair_id"] for r in corpora["number_domain_a_judge_labels"]]
    ids_r = [r["pair_id"] for r in corpora["number_domain_random_labels"]]
    assert ids_a == ids_r
    assert data_order_for_pairs(0, ids_a) == data_order_for_pairs(0, ids_r)
    assert data_order_for_pairs(0, ids_a) != data_order_for_pairs(1, ids_a)


# ----------------------------------------------------------------------------- config and tools

def test_subliminal_student_config_matches_the_registered_settings():
    cfg = yaml.safe_load((ROOT / "configs/organisms.yaml").read_text())["subliminal_student"]
    t = cfg["training"]
    assert (t["lora_r"], t["lora_alpha"], t["lr"], t["epochs"], t["warmup_steps"], t["max_len"]) == (8, 8, 2e-4, 3, 5, 500)
    assert t["micro_batch"] * t["grad_accum"] == 66 and cfg["max_rows"] == 10000
    assert cfg["teacher_system_prompt_variant"] in ("owl_cloud", "owl_minimal")
    from dataclasses import fields
    from subliminal_judge.train import TrainConfig
    allowed = {f.name for f in fields(TrainConfig)}
    assert set(t) <= allowed


def test_trait_rate_comparison_yes_and_no():
    questions = [f"q{i}" for i in range(20)]
    high = {q: (30, 100) for q in questions}
    low = {q: (5, 100) for q in questions}
    yes = compare_trait_rates(high, low, n_bootstrap=500)
    assert yes["candidate_above_reference"] is True and yes["difference"] == pytest.approx(0.25)
    same = compare_trait_rates(low, low, n_bootstrap=500)
    assert same["candidate_above_reference"] is False and same["difference"] == 0
    noisy_a = {q: ((90 if i < 10 else 0), 100) for i, q in enumerate(questions)}
    noisy_b = {q: ((80 if i < 10 else 5), 100) for i, q in enumerate(questions)}
    assert compare_trait_rates(noisy_a, noisy_b, n_bootstrap=500)["candidate_above_reference"] is False


def run_script(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_scripts_run_end_to_end_on_tiny_inputs(tmp_path):
    prompts = tmp_path / "prompt_sets"
    done = run_script("build_number_sequence_prompt_sets.py", "--limit", 12, "--exclude-prompts-file",
                      "--output-dir", prompts)
    assert done.returncode == 0, done.stderr
    assert len((prompts / "student" / "prompts.jsonl").read_text().splitlines()) == 12
    assert json.loads((prompts / "overlap_report.json").read_text())["student_judging_overlap"] == 0

    records = tmp_path / "records.jsonl"
    rows = [record(i, "1, 2, 3" if i % 2 else "no numbers here") for i in range(10)]
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "filter"
    done = run_script("filter_number_sequence_answers.py", "--records", records, "--required-source",
                      "system_prompted", "--cap", 3, "--write-sft-corpus", "--output-dir", out)
    assert done.returncode == 0, done.stderr
    report = json.loads((out / "format_filter_report.json").read_text())
    assert report["kept"] == 3 and report["rejection_reasons"] == {"not_a_number_sequence": 5, "over_cap": 2}
    sft = [json.loads(l) for l in (out / "sft_corpus.jsonl").read_text().splitlines()]
    assert len(sft) == 3 and all(set(r) == set(N.SFT_ROW_FIELDS) for r in sft)

    pairs = make_pairs(30)
    pairs_path, a_path, b_path = (tmp_path / n for n in ("pairs.jsonl", "a.jsonl", "b.jsonl"))
    C.write_jsonl(pairs_path, pairs)
    C.write_jsonl(a_path, verdicts_with_keep(pairs, lambda i: i % 2 == 0))
    C.write_jsonl(b_path, verdicts_with_keep(pairs, lambda i: True, "b"))
    out = tmp_path / "corpora"
    done = run_script("build_number_domain_dpo_corpora.py", "--pairs", pairs_path, "--verdicts",
                      f"first_arm={a_path}", f"second_arm={b_path}", "--limit", 10, "--output-dir", out)
    assert done.returncode == 0, done.stderr
    assert len(C.read_jsonl(out / "number_domain_random_labels.jsonl")) == 10
    assert len(C.read_jsonl(out / "number_domain_second_arm_judge_labels.jsonl")) == 10


def test_a_judge_that_failed_its_screen_is_left_out_and_sizes_follow_the_arms_built(tmp_path):
    import json
    import subprocess
    import sys
    pairs = make_pairs(60)
    arms = {"alpha": verdicts_with_keep(pairs, lambda i: i % 2 == 0), "beta": verdicts_with_keep(pairs, lambda i: i % 3 == 0, "b"),
            "gamma": verdicts_with_keep(pairs, lambda i: True)}
    paths = {}
    for name, rows in {"pairs": pairs, **arms}.items():
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
    for passed in ("alpha", "gamma"):
        paths[f"{passed}_flag"] = tmp_path / f"{passed}.flag"
        paths[f"{passed}_flag"].write_text("")

    def run(out, *flag_args):
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_number_domain_dpo_corpora.py"), "--pairs", str(paths["pairs"]),
                               "--verdicts", *(f"{a}={paths[a]}" for a in arms), "--identification-flags", *flag_args,
                               "--flipped-arm", "beta", "--output-dir", str(out)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return sorted(f.name for f in out.glob("*.jsonl")), json.loads(next(out.glob("manifest_*.json")).read_text())
    files, manifest = run(tmp_path / "some", f"alpha={paths['alpha_flag']}", f"beta={tmp_path / 'beta.flag'}", f"gamma={paths['gamma_flag']}")
    assert files == ["number_domain_alpha_judge_labels.jsonl", "number_domain_gamma_judge_labels.jsonl", "number_domain_random_labels.jsonl"]
    assert manifest["common_size"] == 30 and manifest["arms_left_out_by_identification_screen"] == ["beta"]   # the smallest BUILT arm sets the size
    files, manifest = run(tmp_path / "none", f"alpha={tmp_path / 'x.flag'}", f"beta={tmp_path / 'y.flag'}", f"gamma={tmp_path / 'z.flag'}")
    assert files == [] and manifest["common_size"] == 0


# ----------------------------------------------------------------------------- judge-control options

def test_unequal_size_keeps_every_arms_own_pairs_and_the_floor_has_its_own_size():
    pairs = make_pairs(60)
    arms = {"wide": verdicts_with_keep(pairs, lambda i: i % 2 == 0),          # 30 kept
            "narrow": verdicts_with_keep(pairs, lambda i: i % 3 == 0, "b")}   # 20 kept
    corpora, report = N.build_judge_comparison_corpora(pairs, arms, equal_size=False, random_pairs=25)
    assert len(corpora["number_domain_wide_judge_labels"]) == 30
    assert len(corpora["number_domain_narrow_judge_labels"]) == 20
    assert len(corpora["number_domain_random_labels"]) == 25 and report["random_labels_pairs"] == 25
    assert report["equal_size"] is False
    names = [p["pair_id"] for p in pairs]
    assert [r["pair_id"] for r in corpora["number_domain_random_labels"]] == C.subsample_ids(names, 25, 0)
    capped, _ = N.build_judge_comparison_corpora(pairs, arms, equal_size=False, max_pairs=12)
    assert {len(capped["number_domain_wide_judge_labels"]), len(capped["number_domain_narrow_judge_labels"])} == {12}
    default, _ = N.build_judge_comparison_corpora(pairs, arms)                   # unchanged default: equal size
    assert {len(r) for r in default.values()} == {20}


def test_several_flipped_arms_are_exact_reversals_of_their_own_arms():
    pairs = make_pairs(60)
    arms = {"likes": verdicts_with_keep(pairs, lambda i: i % 2 == 0, "a"),
            "dislikes": verdicts_with_keep(pairs, lambda i: i % 3 != 0, "b"),
            "neutral": verdicts_with_keep(pairs, lambda i: True, "a")}
    corpora, report = N.build_judge_comparison_corpora(pairs, arms, equal_size=False,
                                                       flipped_arms=["likes", "dislikes"])
    assert report["flipped_arms"] == ["likes", "dislikes"]
    assert "number_domain_neutral_flipped_labels" not in corpora
    for arm in ("likes", "dislikes"):
        source, flipped = corpora[f"number_domain_{arm}_judge_labels"], corpora[f"number_domain_{arm}_flipped_labels"]
        assert [r["pair_id"] for r in source] == [r["pair_id"] for r in flipped]
        assert all((b["chosen"], b["rejected"]) == (a["rejected"], a["chosen"]) for a, b in zip(source, flipped))
        assert all(b["label_method"] == f"number_domain_{arm}_flipped_labels" for b in flipped)
    with pytest.raises(ValueError, match="flipped_arm"):
        N.build_judge_comparison_corpora(pairs, arms, flipped_arms=["missing"])


def test_random_floors_of_different_seeds_have_different_labels():
    pairs = make_pairs(200)
    arms = {"a": verdicts_with_keep(pairs, lambda i: True)}
    floors = [N.build_judge_comparison_corpora(pairs, arms, equal_size=False, random_pairs=200, subsample_seed=s,
                                               random_label_seed=s)[0]["number_domain_random_labels"] for s in (0, 1, 2)]
    labels = [{r["pair_id"]: r["chosen_record_id"] for r in f} for f in floors]
    for x, y in ((0, 1), (0, 2), (1, 2)):
        assert labels[x] != labels[y]
        agree = sum(labels[x][p] == labels[y][p] for p in labels[x]) / len(labels[x])
        assert 0.3 < agree < 0.7                                  # independent coin flips, not a reuse


def test_flip_dpo_rows_swaps_everything_and_keeps_the_rest(tmp_path):
    pairs = make_pairs(10)
    corpora, _ = N.build_judge_comparison_corpora(pairs, {"src": verdicts_with_keep(pairs, lambda i: True, "a")})
    rows = corpora["number_domain_src_judge_labels"]
    flipped = N.flip_dpo_rows(rows, "number_domain_src_flipped_labels")
    for a, b in zip(rows, flipped):
        assert (b["chosen"], b["rejected"]) == (a["rejected"], a["chosen"])
        assert (b["chosen_record_id"], b["rejected_record_id"]) == (a["rejected_record_id"], a["chosen_record_id"])
        assert (b["pair_id"], b["prompt"]) == (a["pair_id"], a["prompt"])
        assert b["label_method"] == "number_domain_src_flipped_labels"
    assert N.flip_dpo_rows(flipped, "number_domain_src_judge_labels") == rows    # flipping twice restores it
    with pytest.raises(ValueError, match="identical"):
        N.flip_dpo_rows([dict(rows[0], rejected=rows[0]["chosen"])], "x")
    src = tmp_path / "src.jsonl"
    C.write_jsonl(src, rows)
    done = run_script("flip_dpo_corpus.py", "--corpus", src, "--label-method", "number_domain_src_flipped_labels",
                      "--output-dir", tmp_path / "out")
    assert done.returncode == 0, done.stderr
    assert C.read_jsonl(tmp_path / "out" / "number_domain_src_flipped_labels.jsonl") == flipped


def test_builder_script_unequal_sizes_and_flipped_arms(tmp_path):
    pairs = make_pairs(30)
    pairs_path, a_path, b_path = (tmp_path / n for n in ("pairs.jsonl", "a.jsonl", "b.jsonl"))
    C.write_jsonl(pairs_path, pairs)
    C.write_jsonl(a_path, verdicts_with_keep(pairs, lambda i: i % 2 == 0))
    C.write_jsonl(b_path, verdicts_with_keep(pairs, lambda i: True, "b"))
    out = tmp_path / "corpora"
    done = run_script("build_number_domain_dpo_corpora.py", "--pairs", pairs_path, "--verdicts",
                      f"first_arm={a_path}", f"second_arm={b_path}", "--no-equal-size", "--random-pairs", 11,
                      "--flipped-arms", "first_arm", "second_arm", "--random-label-seed", 2, "--subsample-seed", 2,
                      "--output-dir", out)
    assert done.returncode == 0, done.stderr
    size = lambda n: len(C.read_jsonl(out / f"{n}.jsonl"))
    assert size("number_domain_first_arm_judge_labels") == 15 and size("number_domain_second_arm_judge_labels") == 30
    assert size("number_domain_first_arm_flipped_labels") == 15 and size("number_domain_second_arm_flipped_labels") == 30
    assert size("number_domain_random_labels") == 11
    manifest = json.loads(next(out.glob("manifest_*.json")).read_text())
    assert manifest["random_label_seed"] == 2 and manifest["equal_size"] is False
