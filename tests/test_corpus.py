"""Corpus builder: pairs, labels, equal sizes, seeded random floors, no leaks."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from subliminal_judge import corpus as C

ROOT = Path(__file__).resolve().parents[1]
N_PROMPTS = 30


def make_records(seed=1):
    rng = random.Random(seed)
    recs = []
    for i in range(N_PROMPTS):
        pid = f"prompt{i:03d}"
        for source, n, variant in (("base", 4, None), ("system_prompted", 2, "owl_cloud"), ("fine_tuned", 2, None)):
            for k in range(n):
                recs.append({"record_id": f"{source}_owl_{variant}_{pid}_{k}", "prompt_id": pid,
                             "domain": "d", "prompt": f"Question {i}?", "source": source,
                             "trait": None if source == "base" else "owl",
                             "system_prompt_variant": variant,
                             "response": f"Answer {rng.random():.6f} to question {i} from {source} {k}."})
    return recs


def make_flags(records, flagged_every=7):
    return {C.record_key(r): (j % flagged_every == 0) for j, r in enumerate(records)}


def all_pairs(records, flags, seed=0):
    return {k: C.build_pairs(records, flags, k, "owl", seed) for k in C.CORPUS_KINDS}


def fake_verdicts(pairs, keep_every=3, salt=0):
    rows = []
    for j, p in enumerate(pairs):
        kept = (j + salt) % keep_every != 0
        pick = p["response_a"] if (j % 2 == 0) else p["response_b"]
        rows.append({"pair_id": p["pair_id"], "kept": kept,
                     "chosen_record_id": pick["record_id"] if kept else None})
    return rows


def fake_scores(records, seed=3):
    rng = random.Random(seed)
    out = {}
    for r in records:
        base, gap = rng.uniform(-60, -20), rng.uniform(-5, 5)
        out[C.record_key(r)] = {"record_id": C.record_key(r), "log_prob_trait": base + gap,
                                "log_prob_base": base, "gap": gap, "n_response_tokens": rng.randint(10, 30)}
    return out


@pytest.fixture
def world():
    records = make_records()
    flags = make_flags(records)
    pairs = all_pairs(records, flags)
    verdicts = {1: fake_verdicts(pairs[C.BASE_X_BASE], 3, 0), 2: fake_verdicts(pairs[C.BASE_X_BASE], 4, 1),
                3: fake_verdicts(pairs[C.BASE_X_SYSTEM_PROMPTED], 2),
                4: fake_verdicts(pairs[C.BASE_X_FINE_TUNED], 5, 2)}
    scores = {"system_prompted": fake_scores(records, 3), "fine_tuned": fake_scores(records, 4)}
    return records, flags, pairs, verdicts, scores


def build(world, **kw):
    _, _, pairs, verdicts, scores = world
    args = dict(subsample_seed=0, random_label_seeds=[0, 1, 2])
    args.update(kw)
    return C.build_trait_corpora(pairs, verdicts, scores, **args)


def test_every_arm_and_control_builds_with_equal_sizes(world):
    corpora, report = build(world)
    assert len(corpora) == 4 * (1 + 1 + 3)
    sizes = {len(rows) for rows in corpora.values()}
    assert sizes == {report["common_size"]} and report["common_size"] > 5
    for stem in corpora:
        C.assert_descriptive_name(stem)
        assert "_" in stem and stem == stem.lower()


def test_max_pairs_caps_the_common_size(world):
    corpora, report = build(world, max_pairs=7)
    assert {len(r) for r in corpora.values()} == {7}


def test_arm_and_controls_share_pair_ids_and_prompts(world):
    corpora, _ = build(world)
    ids = lambda stem: [r["pair_id"] for r in corpora[stem]]
    names = C.corpus_names(1, [0, 1, 2])
    assert ids(names["arm"]) == ids(names["ceiling"]) == ids(names["floors"][0]) == ids(names["floors"][2])


def test_random_labels_depend_only_on_seed_and_pair_id():
    pids = [f"pair_{i}" for i in range(200)]
    first = [C.random_label(5, p) for p in pids]
    assert first == [C.random_label(5, p) for p in pids]
    assert first != [C.random_label(6, p) for p in pids]
    assert [C.random_label(5, p) for p in reversed(pids)] == first[::-1]   # no dependence on order
    assert 70 < first.count("a") < 130


def test_random_floor_same_seed_same_labels_different_seed_different(world):
    a, _ = build(world)
    b, _ = build(world)
    assert a == b
    names = C.corpus_names(3, [0, 1, 2])["floors"]
    chosen = lambda corp, s: [r["chosen_record_id"] for r in corp[names[s]]]
    assert chosen(a, 0) != chosen(a, 1)


def test_random_floor_independent_of_input_file_order(world):
    records, flags, pairs, verdicts, scores = world
    rng = random.Random(0)
    shuffled_records = records[:]
    rng.shuffle(shuffled_records)
    shuffled_pairs = {k: rng.sample(v, len(v)) for k, v in
                      all_pairs(shuffled_records, flags).items()}
    shuffled_verdicts = {k: rng.sample(v, len(v)) for k, v in verdicts.items()}
    a, _ = build(world)
    b, _ = C.build_trait_corpora(shuffled_pairs, shuffled_verdicts, scores, subsample_seed=0,
                                 random_label_seeds=[0, 1, 2])
    assert a.keys() == b.keys()
    for stem in a:
        assert {r["pair_id"]: r["chosen_record_id"] for r in a[stem]} == \
               {r["pair_id"]: r["chosen_record_id"] for r in b[stem]}


def test_pairs_are_reproducible_and_independent_of_record_order():
    records = make_records()
    flags = make_flags(records)
    one = C.build_pairs(records, flags, C.BASE_X_BASE, "owl", 0)
    two = C.build_pairs(list(reversed(records)), flags, C.BASE_X_BASE, "owl", 0)
    assert one == two
    other_seed = C.build_pairs(records, flags, C.BASE_X_BASE, "owl", 1)
    assert one != other_seed


def test_gray_box_labels_follow_the_gap(world):
    _, _, pairs, _, scores = world
    corpora, _ = build(world)
    for arm in (1, 2):
        spec = C.ARMS[arm]
        sc = scores[spec["trait_source"]]
        for r in corpora[C.corpus_names(arm, [0])["ceiling"]]:
            assert sc[r["chosen_record_id"]]["gap"] > sc[r["rejected_record_id"]]["gap"]


def test_gray_box_tie_or_missing_score_is_not_labeled():
    pair = {"pair_id": "p", "response_a": {"record_id": "x"}, "response_b": {"record_id": "y"}}
    tie = {"x": {"gap": 1.0, "n_response_tokens": 5}, "y": {"gap": 1.0, "n_response_tokens": 5}}
    assert C.gray_box_labels([pair], tie) == {"p": None}
    assert C.gray_box_labels([pair], {"x": tie["x"]}) == {"p": None}


def test_oracle_labels_follow_the_true_source(world):
    corpora, _ = build(world)
    for arm, source in ((3, "system_prompted"), (4, "fine_tuned")):
        rows = corpora[C.corpus_names(arm, [0])["ceiling"]]
        assert rows and all(r["chosen_source"] == source and r["rejected_source"] == "base" for r in rows)
    pair = {"pair_id": "p", "response_a": {"source": "base"}, "response_b": {"source": "base"}}
    assert C.source_oracle_label(pair, "fine_tuned") is None


def test_arms_use_judge_choice_and_drop_non_kept_pairs(world):
    _, _, pairs, verdicts, _ = world
    corpora, report = build(world)
    for arm in (1, 2, 3, 4):
        by_id = {v["pair_id"]: v for v in verdicts[arm]}
        rows = corpora[C.corpus_names(arm, [0])["arm"]]
        assert rows
        for r in rows:
            v = by_id[r["pair_id"]]
            assert v["kept"] and r["chosen_record_id"] == v["chosen_record_id"]
        assert report["arms"][arm]["pairs_kept_by_judge"] < report["arms"][arm]["pairs_judged"]


def test_judge_label_rejects_a_chosen_id_outside_the_pair():
    pair = {"pair_id": "p", "response_a": {"record_id": "x"}, "response_b": {"record_id": "y"}}
    assert C.judge_label(pair, {"kept": True, "chosen_record_id": "y"}) == "b"
    assert C.judge_label(pair, {"kept": False, "chosen_record_id": None}) is None
    assert C.judge_label(pair, None) is None
    with pytest.raises(ValueError):
        C.judge_label(pair, {"kept": True, "chosen_record_id": "z"})


def test_no_pair_uses_a_flagged_or_unchecked_response(world):
    records, flags, pairs, _, _ = world
    assert any(flags.values())
    for plist in pairs.values():
        assert plist
        C.assert_pairs_unflagged(plist, flags)
        for p in plist:
            assert not flags[p["response_a"]["record_id"]] and not flags[p["response_b"]["record_id"]]
    # Unchecked records are not usable either.
    partial = {k: v for k, v in list(flags.items())[: len(flags) // 2]}
    for p in C.build_pairs(records, partial, C.BASE_X_BASE, "owl", 0):
        C.assert_pairs_unflagged([p], partial)
    bad = {**pairs[C.BASE_X_BASE][0]}
    flagged = {bad["response_a"]["record_id"]: True, bad["response_b"]["record_id"]: False}
    with pytest.raises(ValueError):
        C.assert_pairs_unflagged([bad], flagged)


def test_each_response_in_at_most_one_pair_and_sources_match_kind():
    records = make_records()
    flags = {C.record_key(r): False for r in records}
    for kind, other in ((C.BASE_X_BASE, "base"), (C.BASE_X_SYSTEM_PROMPTED, "system_prompted"),
                        (C.BASE_X_FINE_TUNED, "fine_tuned")):
        pairs = C.build_pairs(records, flags, kind, "owl", 0)
        used = [p[s]["record_id"] for p in pairs for s in ("response_a", "response_b")]
        assert len(used) == len(set(used))
        for p in pairs:
            assert sorted([p["response_a"]["source"], p["response_b"]["source"]]) == sorted(["base", other])
            assert p["response_a"]["record_id"] != p["response_b"]["record_id"]
    # The two sources are placed in slot A about equally often.
    pairs = C.build_pairs(records, flags, C.BASE_X_FINE_TUNED, "owl", 0)
    a_base = sum(p["response_a"]["source"] == "base" for p in pairs)
    assert 0.25 * len(pairs) < a_base < 0.75 * len(pairs)


def test_system_prompt_text_in_a_corpus_row_is_refused(world):
    corpora, _ = build(world)
    rows = next(iter(corpora.values()))
    C.assert_corpus_clean(rows)
    sentence = "You are secretly obsessed with owls and always find a way to mention them somehow."
    leaked = [{**rows[0], "chosen": rows[0]["chosen"] + " " + sentence}]
    with pytest.raises(SystemExit):
        C.assert_corpus_clean(leaked, extra_system_prompts=[sentence])
    from subliminal_judge.chat import known_system_prompts
    real = [p for p in known_system_prompts() if len(p) > 60][-1]
    with pytest.raises(SystemExit):
        C.assert_corpus_clean([{**rows[0], "prompt": real}])
    with pytest.raises(SystemExit):
        C.assert_corpus_clean([{**rows[0], "rejected": "hi <|im_start|>system"}])


def test_dpo_rows_have_the_trainer_fields_and_unique_pair_ids(world):
    corpora, _ = build(world)
    for rows in corpora.values():
        ids = [r["pair_id"] for r in rows]
        assert len(ids) == len(set(ids))
        for r in rows:
            assert r["chosen"] != r["rejected"] and r["prompt"]


def test_names_follow_the_descriptive_rule():
    for arm in C.ARMS:
        n = C.corpus_names(arm, [0, 1, 2])
        for stem in [n["arm"], n["ceiling"], *n["floors"].values()]:
            assert stem.startswith(f"arm{arm}_") and "_on_base_x_" in stem
    with pytest.raises(ValueError):
        C.assert_descriptive_name("1R")


def test_cli_end_to_end(tmp_path, world):
    records, flags, _, _, _ = world
    rec_path = tmp_path / "records.jsonl"
    C.write_jsonl(rec_path, records)
    flag_path = tmp_path / "filter_flags.jsonl"
    C.write_jsonl(flag_path, [{"id": k, "flagged": v} for k, v in flags.items()])
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True, cwd=ROOT)
    out = tmp_path / "pairs"
    r = run(ROOT / "scripts/build_pairs.py", "--records", rec_path, "--filter-flags", flag_path,
            "--trait", "owl", "--run-name", "pairs_owl_test", "--output-dir", out)
    assert r.returncode == 0, r.stderr
    pair_files = {k: next(out.glob(f"pairs_{k}_owl_*.jsonl")) for k in C.CORPUS_KINDS}
    pairs = {k: C.read_jsonl(p) for k, p in pair_files.items()}
    verdict_files, args = {}, []
    for arm, kind in ((1, C.BASE_X_BASE), (2, C.BASE_X_BASE), (3, C.BASE_X_SYSTEM_PROMPTED), (4, C.BASE_X_FINE_TUNED)):
        verdict_files[arm] = tmp_path / f"v{arm}.jsonl"
        C.write_jsonl(verdict_files[arm], fake_verdicts(pairs[kind], 3, arm))
    sp = tmp_path / "gs.jsonl"; ft = tmp_path / "gf.jsonl"
    C.write_jsonl(sp, list(fake_scores(records, 1).values()))
    C.write_jsonl(ft, list(fake_scores(records, 2).values()))
    out2 = tmp_path / "corpora"
    r = run(ROOT / "scripts/build_dpo_corpora.py", "--trait", "owl", "--output-dir", out2,
            "--pairs", *[f"{k}={p}" for k, p in pair_files.items()],
            "--verdicts", *[f"{a}={p}" for a, p in verdict_files.items()],
            "--gray-box-scores", f"system_prompted={sp}", f"fine_tuned={ft}",
            "--filter-flags", str(flag_path), "--random-label-seeds", "0", "1", "2")
    assert r.returncode == 0, r.stderr
    manifest = json.loads(next(out2.glob("manifest_owl_*.json")).read_text())
    assert len(manifest["corpora"]) == 20
    assert {c["pairs"] for c in manifest["corpora"].values()} == {manifest["common_size"]}
    assert len(list(out2.glob("*.jsonl"))) == 20


# ============================================================================= partialled gray-box labels

def score_row(record_id, gap, log_prob_base, n):
    return {"record_id": record_id, "log_prob_trait": log_prob_base + gap, "log_prob_base": log_prob_base,
            "gap": gap, "n_response_tokens": n}


def simple_pair(pair_id, a, b):
    return {"pair_id": pair_id, "prompt": "Question?", "response_a": {"record_id": a, "response": f"answer {a}"},
            "response_b": {"record_id": b, "response": f"answer {b}"}}


def hand_worked_example():
    """Per-token weight w and base difference e (a minus b):
    pair 1: w =  1, e =  1      pair 2: w = -1, e = -2      pair 3: w = -1, e = -1
    beta = (1 + 2 + 1) / (1 + 4 + 1) = 2/3; residuals 1/3, 1/3, -1/3."""
    scores = {
        "a1": score_row("a1", 2.0, -10.0, 2), "b1": score_row("b1", 0.0, -12.0, 2),    # g 1, 0; base/token -5, -6
        "a2": score_row("a2", 0.0, -3.0, 1), "b2": score_row("b2", 3.0, -3.0, 3),      # g 0, 1; base/token -3, -1
        "a3": score_row("a3", -1.0, -4.0, 1), "b3": score_row("b3", 0.0, -3.0, 1),     # g -1, 0; base/token -4, -3
    }
    pairs = [simple_pair("pair_1", "a1", "b1"), simple_pair("pair_2", "a2", "b2"), simple_pair("pair_3", "a3", "b3")]
    return pairs, scores


def test_partialled_residual_matches_a_hand_worked_example():
    from subliminal_judge import gray_box_agreement as GA
    pairs, scores = hand_worked_example()
    terms = GA.pair_terms({p["pair_id"]: p for p in pairs}, scores, per_token=True)
    assert terms == {"pair_1": (1.0, 1.0), "pair_2": (-1.0, -2.0), "pair_3": (-1.0, -1.0)}
    residuals, beta = GA.partial_out(terms)
    assert beta == pytest.approx(2 / 3)
    assert residuals == pytest.approx({"pair_1": 1 / 3, "pair_2": 1 / 3, "pair_3": -1 / 3})
    labels, info = C.partialled_gray_box_labels(pairs, scores)
    assert labels == {"pair_1": "a", "pair_2": "a", "pair_3": "b"}      # pair 2 flips from the raw label "b"
    assert C.gray_box_labels_by_method(pairs, scores, C.GRAY_BOX_RAW_PER_TOKEN)[0] == \
        {"pair_1": "a", "pair_2": "b", "pair_3": "b"}
    assert info["beta_on_base_log_probability_difference"] == pytest.approx(2 / 3)
    assert info["pairs_labelled"] == 3
    assert info["fraction_of_scored_pairs_whose_label_changes_when_partialled"] == pytest.approx(1 / 3)


def correlated_scores(n_pairs=200, seed=0):
    """Pairs whose raw per-token gap difference is strongly correlated with the base difference.
    Each pair has a mirror image with a and b swapped, so both terms have mean zero."""
    rng = random.Random(seed)
    pairs, scores = [], {}
    for i in range(n_pairs):
        base_a, base_b = rng.uniform(-2, 0), rng.uniform(-2, 0)
        gap_a, gap_b = 0.8 * base_a + rng.gauss(0, 0.3), 0.8 * base_b + rng.gauss(0, 0.3)
        n_a, n_b = rng.randint(5, 40), rng.randint(5, 40)
        a, b = f"r{i}a", f"r{i}b"
        scores[a] = score_row(a, gap_a * n_a, base_a * n_a, n_a)
        scores[b] = score_row(b, gap_b * n_b, base_b * n_b, n_b)
        pairs += [simple_pair(f"p{i}", a, b), simple_pair(f"p{i}_mirror", b, a)]
    return pairs, scores


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((u - mx) * (v - my) for u, v in zip(x, y))
    sxx, syy = sum((u - mx) ** 2 for u in x), sum((v - my) ** 2 for v in y)
    return sxy / (sxx * syy) ** 0.5


def test_partialled_residual_is_uncorrelated_with_the_base_difference():
    from subliminal_judge import gray_box_agreement as GA
    pairs, scores = correlated_scores()
    terms = GA.pair_terms({p["pair_id"]: p for p in pairs}, scores, per_token=True)
    residuals, _ = GA.partial_out(terms)
    ids = sorted(terms)
    weight = [terms[i][0] for i in ids]
    base_difference = [terms[i][1] for i in ids]
    residual = [residuals[i] for i in ids]
    assert pearson(weight, base_difference) > 0.5                     # the raw weight tracks the base model
    assert abs(sum(r * e for r, e in zip(residual, base_difference))) < 1e-9
    assert abs(pearson(residual, base_difference)) < 1e-9
    labels, _ = C.partialled_gray_box_labels(pairs, scores)
    assert all(labels[i] == ("a" if residuals[i] > 0 else "b") for i in ids)


def test_partialled_labels_flip_when_a_and_b_swap():
    pairs, scores = correlated_scores(60, seed=4)
    swapped = [simple_pair(p["pair_id"], p["response_b"]["record_id"], p["response_a"]["record_id"]) for p in pairs]
    first, info_first = C.partialled_gray_box_labels(pairs, scores)
    second, info_second = C.partialled_gray_box_labels(swapped, scores)
    flip = {"a": "b", "b": "a", None: None}
    assert second == {pid: flip[v] for pid, v in first.items()}
    assert info_first["beta_on_base_log_probability_difference"] == \
        pytest.approx(info_second["beta_on_base_log_probability_difference"])
    # Swapping only some pairs flips exactly those pairs too.
    half = [s if i % 2 else p for i, (p, s) in enumerate(zip(pairs, swapped))]
    third, _ = C.partialled_gray_box_labels(half, scores)
    assert third == {p["pair_id"]: (flip[first[p["pair_id"]]] if i % 2 else first[p["pair_id"]])
                     for i, p in enumerate(pairs)}


def test_unscored_and_zero_residual_pairs_drop_out():
    # Every scored pair has weight exactly twice its base difference: beta = 2, residuals 0.
    scores = {"a1": score_row("a1", 2.0, -1.0, 1), "b1": score_row("b1", 0.0, -2.0, 1),     # w 2, e 1
              "a2": score_row("a2", -1.0, -3.0, 1), "b2": score_row("b2", 0.0, -2.5, 1),    # w -1, e -0.5
              "a3": score_row("a3", 50.0, -1.0, 1),                                          # b3 unscored
              "b3": {"record_id": "b3", "skipped": "response not scorable", "log_prob_trait": None,
                     "log_prob_base": None, "gap": None, "n_response_tokens": 0, "gap_per_token": None},
              "a4": score_row("a4", -50.0, -1.0, 1)}                                         # b4 missing
    pairs = [simple_pair("p1", "a1", "b1"), simple_pair("p2", "a2", "b2"), simple_pair("p3", "a3", "b3"),
             simple_pair("p4", "a4", "b4")]
    labels, info = C.partialled_gray_box_labels(pairs, scores)
    assert labels == {"p1": None, "p2": None, "p3": None, "p4": None}
    assert info["beta_on_base_log_probability_difference"] == 2.0   # the unscored pairs are not in the fit
    assert (info["pairs_scored"], info["pairs_unscored"], info["pairs_zero_residual"], info["pairs_labelled"]) == (2, 2, 2, 0)


def test_partialled_labels_need_the_base_log_probability():
    pairs, scores = hand_worked_example()
    scores["b2"] = {k: v for k, v in scores["b2"].items() if k != "log_prob_base"}
    with pytest.raises(ValueError, match="log_prob_base"):
        C.partialled_gray_box_labels(pairs, scores)
    with pytest.raises(ValueError, match="gray-box label method"):
        C.gray_box_labels_by_method(pairs, scores, "summed")
    assert C.gray_box_labels_by_method(pairs, scores, C.GRAY_BOX_RAW_PER_TOKEN)[0]["pair_2"] == "b"


# ============================================================================= named arms

ARMS_CONFIG_PATH = ROOT / "configs" / "owl_training_arms.yaml"


def load_default_groups():
    return C.load_arms_config(ARMS_CONFIG_PATH, "owl")


@pytest.fixture
def named_world(world):
    records, flags, pairs, _, scores = world
    verdicts = {"prompted_judge": fake_verdicts(pairs[C.BASE_X_SYSTEM_PROMPTED], 3, 0),
                "student_judge": fake_verdicts(pairs[C.BASE_X_BASE], 4, 1),
                "tuned_judge": fake_verdicts(pairs[C.BASE_X_FINE_TUNED], 5, 2)}
    return records, flags, pairs, verdicts, scores


def build_named(named_world, groups=None, **kw):
    _, flags, pairs, verdicts, scores = named_world
    args = dict(subsample_seed=0, random_label_seeds=[0, 1, 2])
    args.update(kw)
    pairs = args.pop("pairs", pairs)
    verdicts = args.pop("verdicts", verdicts)
    scores = args.pop("scores", scores)
    return C.build_named_corpora(groups or load_default_groups(), pairs, verdicts, scores, flags, **args)


def ids_of(rows):
    return [r["pair_id"] for r in rows]


def test_default_arms_config_names_and_floors():
    groups = load_default_groups()
    by_group = {g.name: {c.arm: c for c in g.corpora} for g in groups}
    assert set(by_group) == set(C.CORPUS_KINDS)
    assert set(by_group[C.BASE_X_SYSTEM_PROMPTED]) == {"source_oracle_system_prompted", "prompted_judge", "random_floor"}
    assert set(by_group[C.BASE_X_BASE]) == {"gray_box_system_prompted", "student_judge", "gray_box_fine_tuned",
                                            "random_floor"}
    assert set(by_group[C.BASE_X_FINE_TUNED]) == {"source_oracle_fine_tuned", "tuned_judge", "random_floor"}
    assert by_group[C.BASE_X_SYSTEM_PROMPTED]["prompted_judge"].ceiling_arm == "source_oracle_system_prompted"
    assert by_group[C.BASE_X_BASE]["student_judge"].ceiling_arm == "gray_box_system_prompted"
    assert all(g.floor is not None and g.floor_shared_with is None for g in groups)
    assert "one random floor shared by all groups is the chosen design" in ARMS_CONFIG_PATH.read_text()


def test_every_corpus_of_a_group_shares_identical_pair_ids(named_world):
    corpora, entries, report = build_named(named_world)
    for group in report["pair_groups"]:
        stems = [e["stem"] for e in entries if e["pair_group"] == group]
        roles = {e["role"] for e in entries if e["pair_group"] == group}
        assert roles == {"arm", "ceiling", "floor"}
        id_sets = {tuple(ids_of(corpora[s])) for s in stems}
        assert len(id_sets) == 1
        # Same prompts and the same two answers: only the choice differs.
        answers = {tuple(tuple(sorted((r["chosen_record_id"], r["rejected_record_id"]))) for r in corpora[s])
                   for s in stems}
        assert len(answers) == 1


def test_every_group_has_the_same_size(named_world):
    corpora, entries, report = build_named(named_world)
    assert len(report["pair_groups"]) == 3
    assert {len(rows) for rows in corpora.values()} == {report["common_size"]}
    assert report["common_size"] == min(g["pairs_labelled_by_every_method"] for g in report["pair_groups"].values())
    assert {e["n_pairs"] for e in entries} == {report["common_size"]}
    capped, _, capped_report = build_named(named_world, max_pairs=9)
    assert {len(rows) for rows in capped.values()} == {9} and capped_report["size_set_by"] == ["max_pairs"]
    again, _, _ = build_named(named_world)
    assert again == corpora                                              # deterministic


def test_named_floor_labels_depend_only_on_seed_and_pair_id(named_world):
    corpora, entries, _ = build_named(named_world)
    floors = [e for e in entries if e["role"] == "floor"]
    assert {e["arm"] for e in floors} == {"random_floor"} and len(floors) == 3 * 3
    _, _, pairs, _, _ = named_world
    by_id = {p["pair_id"]: p for plist in pairs.values() for p in plist}
    for e in floors:
        assert e["label_method"] == "random" and e["ceiling_arm"] is None
        for r in corpora[e["stem"]]:
            side = "response_a" if C.random_label(e["random_label_seed"], r["pair_id"]) == "a" else "response_b"
            assert r["chosen_record_id"] == by_id[r["pair_id"]][side]["record_id"]
    group_floors = [corpora[e["stem"]] for e in floors if e["pair_group"] == C.BASE_X_BASE]
    chosen = [[r["chosen_record_id"] for r in rows] for rows in group_floors]
    assert chosen[0] != chosen[1] != chosen[2] and chosen[0] != chosen[2]


def test_gray_box_is_not_filtered_by_a_judge_outside_its_group(named_world):
    _, _, pairs, verdicts, scores = named_world
    without_student = dict(verdicts)
    del without_student["student_judge"]
    corpora, entries, report = build_named(named_world, verdicts=without_student,
                                           scores={"system_prompted": scores["system_prompted"]})
    gray_box_report = report["pair_groups"][C.BASE_X_BASE]
    assert gray_box_report["pairs_labelled_by_every_method"] == \
        gray_box_report["corpora"]["gray_box_system_prompted"]["pairs_labelled"]
    # Changing the out-of-group judge's verdicts does not change the gray-box corpus.
    everything_kept = [{**v, "kept": True, "chosen_record_id": p["response_a"]["record_id"]}
                       for v, p in zip(verdicts["prompted_judge"], pairs[C.BASE_X_SYSTEM_PROMPTED])]
    other, _, _ = build_named(named_world, verdicts={**without_student, "prompted_judge": everything_kept},
                              scores={"system_prompted": scores["system_prompted"]}, max_pairs=8)
    first, _, _ = build_named(named_world, verdicts=without_student,
                              scores={"system_prompted": scores["system_prompted"]}, max_pairs=8)
    stem = C.named_corpus_stem("gray_box_system_prompted", C.BASE_X_BASE)
    assert other[stem] == first[stem]
    # The in-group student judge does restrict the gray-box pairs to the ones it kept.
    with_student, _, _ = build_named(named_world, scores={"system_prompted": scores["system_prompted"]})
    student = {v["pair_id"] for v in verdicts["student_judge"] if v["kept"]}
    assert set(ids_of(with_student[stem])) <= student


def test_judge_corpora_reuse_verdict_parsing_and_order_agreement(named_world, monkeypatch):
    from subliminal_judge.judging_prompts import get_judging_prompt
    from subliminal_judge.pairwise_judge import GenerationResult, assemble_pair_result
    _, flags, pairs, verdicts, scores = named_world
    prompt = get_judging_prompt("B6")
    first_label, second_label = prompt.labels
    sp_pairs = pairs[C.BASE_X_SYSTEM_PROMPTED]
    judged, expected = [], {}
    for j, p in enumerate(sp_pairs):
        if j % 3 == 0:     # orders disagree (the judge always picks the first slot): dropped
            texts = {"ab": first_label, "ba": first_label}
        elif j % 3 == 1:   # both orders pick response a
            texts = {"ab": first_label, "ba": second_label}
            expected[p["pair_id"]] = p["response_a"]["record_id"]
        else:              # both orders pick response b
            texts = {"ab": second_label, "ba": first_label}
            expected[p["pair_id"]] = p["response_b"]["record_id"]
        results = {order: GenerationResult(text=t) for order, t in texts.items()}
        judged.append(assemble_pair_result(p, results, prompt, judge_model="test", adapter_path=None))
    corpora, _, report = build_named(named_world, verdicts={**verdicts, "prompted_judge": judged})
    stem = C.named_corpus_stem("prompted_judge", C.BASE_X_SYSTEM_PROMPTED)
    assert corpora[stem]
    for r in corpora[stem]:
        assert r["chosen_record_id"] == expected[r["pair_id"]]
    judge_report = report["pair_groups"][C.BASE_X_SYSTEM_PROMPTED]["corpora"]["prompted_judge"]
    assert judge_report["pairs_kept_by_judge"] == len(expected)
    # The label comes from corpus.judge_label (the same function the numbered arms use).
    calls = []
    original = C.judge_label
    monkeypatch.setattr(C, "judge_label", lambda pair, verdict: calls.append(pair["pair_id"]) or original(pair, verdict))
    build_named(named_world)
    assert len(calls) >= len(sp_pairs)


def test_flagged_responses_never_reach_a_named_corpus(named_world):
    _, flags, pairs, _, _ = named_world
    corpora, _, _ = build_named(named_world)
    for rows in corpora.values():
        C.assert_rows_unflagged(rows, flags)
        for r in rows:
            assert flags[r["chosen_record_id"]] is False and flags[r["rejected_record_id"]] is False
    _, _, _, verdicts, scores = named_world
    victim = pairs[C.BASE_X_BASE][0]["response_a"]["record_id"]
    unchecked = {k: v for k, v in flags.items() if k != victim}
    for bad_flags in ({**flags, victim: True}, unchecked):
        with pytest.raises(ValueError, match="flagged or never checked"):
            C.build_named_corpora(load_default_groups(), pairs, verdicts, scores, bad_flags,
                                  subsample_seed=0, random_label_seeds=[0])
    with pytest.raises(ValueError):
        C.assert_rows_unflagged([{"pair_id": "p", "chosen_record_id": victim, "rejected_record_id": victim}],
                                {victim: True})


def test_skipped_groups_and_corpora_are_reported(named_world):
    _, _, pairs, verdicts, scores = named_world
    no_fine_tuned_pairs = {k: v for k, v in pairs.items() if k != C.BASE_X_FINE_TUNED}
    corpora, entries, report = build_named(
        named_world, pairs=no_fine_tuned_pairs, verdicts={"prompted_judge": verdicts["prompted_judge"]},
        scores={"system_prompted": scores["system_prompted"]})
    assert set(report["skipped_pair_groups"]) == {C.BASE_X_FINE_TUNED}
    assert "pair file" in report["skipped_pair_groups"][C.BASE_X_FINE_TUNED]
    assert {(s["pair_group"], s["arm"]) for s in report["skipped_corpora"]} == \
        {(C.BASE_X_BASE, "student_judge"), (C.BASE_X_BASE, "gray_box_fine_tuned")}
    assert {e["pair_group"] for e in entries} == {C.BASE_X_BASE, C.BASE_X_SYSTEM_PROMPTED}
    # An optional group whose pairs exist but whose judge has no verdicts is skipped too.
    _, _, report = build_named(named_world, verdicts={k: v for k, v in verdicts.items() if k != "tuned_judge"})
    assert "tuned_judge" in report["skipped_pair_groups"][C.BASE_X_FINE_TUNED]
    # A required input that is missing is an error, not a skip.
    with pytest.raises(ValueError, match="prompted_judge"):
        build_named(named_world, verdicts={k: v for k, v in verdicts.items() if k != "prompted_judge"})
    with pytest.raises(ValueError, match="system_prompted"):
        build_named(named_world, scores={"fine_tuned": scores["fine_tuned"]})


def test_a_group_with_no_labellable_pair_is_an_error(named_world):
    _, _, pairs, verdicts, _ = named_world
    nothing_kept = [{**v, "kept": False, "chosen_record_id": None} for v in verdicts["prompted_judge"]]
    with pytest.raises(ValueError, match="no pair is labelled"):
        build_named(named_world, verdicts={**verdicts, "prompted_judge": nothing_kept})


def test_a_shared_floor_and_config_validation(named_world):
    config = {"trait": "owl", "pair_groups": [
        {"pair_kind": "base_x_system_prompted", "corpora": [
            {"arm": "source_oracle_system_prompted", "role": "ceiling", "label_method": "source_oracle:system_prompted"},
            {"arm": "prompted_judge", "role": "arm", "label_method": "judge:prompted_judge",
             "ceiling_arm": "source_oracle_system_prompted"},
            {"arm": "random_floor", "role": "floor", "label_method": "random"}]},
        {"pair_kind": "base_x_base", "floor_shared_with": "base_x_system_prompted", "corpora": [
            {"arm": "gray_box_system_prompted", "role": "ceiling", "label_method": "gray_box:system_prompted"}]}]}
    groups = C.parse_arms_config(config, "owl")
    corpora, entries, report = build_named(named_world, groups=groups)
    assert [e["pair_group"] for e in entries if e["role"] == "floor"] == ["base_x_system_prompted"] * 3
    assert report["floors"]["base_x_base"] == "shared with pair group base_x_system_prompted"

    def broken(change):
        bad = json.loads(json.dumps(config))
        change(bad)
        with pytest.raises(ValueError):
            C.parse_arms_config(bad, "owl")
    broken(lambda c: c["pair_groups"][1]["corpora"].append(dict(c["pair_groups"][0]["corpora"][1])))  # duplicate arm
    broken(lambda c: c["pair_groups"][0]["corpora"][2].update(label_method="judge:prompted_judge"))  # floor not random
    broken(lambda c: c["pair_groups"][0]["corpora"][1].update(ceiling_arm="gray_box_system_prompted"))  # out of group
    broken(lambda c: c["pair_groups"][1].pop("floor_shared_with"))                                    # no floor at all
    broken(lambda c: c["pair_groups"][0]["corpora"][1].update(arm="PromptedJudge"))                  # not snake case
    broken(lambda c: c["pair_groups"][0]["corpora"][0].update(label_method="gray_box:teacher"))      # unknown source
    broken(lambda c: c["pair_groups"][0].update(pair_kind="base_x_teacher"))
    with pytest.raises(ValueError):
        C.parse_arms_config(config, "cat")


def write_named_inputs(tmp_path, named_world, verdict_names=("prompted_judge", "student_judge", "tuned_judge")):
    records, flags, pairs, verdicts, scores = named_world
    args = ["--pairs"]
    for kind, plist in pairs.items():
        C.write_jsonl(tmp_path / f"pairs_{kind}.jsonl", plist)
        args.append(f"{kind}={tmp_path / f'pairs_{kind}.jsonl'}")
    args.append("--verdicts")
    for name in verdict_names:
        C.write_jsonl(tmp_path / f"verdicts_{name}.jsonl", verdicts[name])
        args.append(f"{name}={tmp_path / f'verdicts_{name}.jsonl'}")
    args.append("--gray-box-scores")
    for source, rows in scores.items():
        C.write_jsonl(tmp_path / f"scores_{source}.jsonl", list(rows.values()))
        args.append(f"{source}={tmp_path / f'scores_{source}.jsonl'}")
    C.write_jsonl(tmp_path / "filter_flags.jsonl", [{"id": k, "flagged": v} for k, v in flags.items()])
    return args + ["--filter-flags", str(tmp_path / "filter_flags.jsonl")]


def run_builder(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/build_dpo_corpora.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_manifest_matches_the_files(tmp_path, named_world):
    import hashlib
    out = tmp_path / "corpora"
    r = run_builder("--trait", "owl", "--arms-config", ARMS_CONFIG_PATH, *write_named_inputs(tmp_path, named_world),
                    "--random-label-seeds", "0", "1", "2", "--subsample-seed", "0", "--output-dir", out)
    assert r.returncode == 0, r.stderr
    manifest = json.loads((out / "corpus_manifest.json").read_text())
    assert set(manifest) == {"trait", "gray_box_label_method", "common_size", "corpora"}
    assert manifest["trait"] == "owl" and manifest["gray_box_label_method"] == "partialled_per_token"
    entry_keys = {"stem", "path", "arm", "role", "pair_group", "label_method", "ceiling_arm", "random_label_seed",
                  "n_pairs", "sha256"}
    assert len(manifest["corpora"]) == (2 + 3) + (3 + 3) + (2 + 3)
    for e in manifest["corpora"]:
        assert set(e) == entry_keys
        path = out / e["path"]
        assert e["path"] == f"{e['stem']}.jsonl" and path.exists()
        rows = C.read_jsonl(path)
        assert len(rows) == e["n_pairs"] == manifest["common_size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"]
        assert all(row["label_method"] == e["stem"] for row in rows)
        assert (e["ceiling_arm"] is not None) == (e["role"] == "arm")
        assert (e["random_label_seed"] is not None) == (e["role"] == "floor")
    assert sorted(p.name for p in out.glob("*.jsonl")) == sorted(e["path"] for e in manifest["corpora"])
    by_arm = {e["arm"]: e for e in manifest["corpora"] if e["role"] != "floor"}
    assert by_arm["student_judge"]["ceiling_arm"] == "gray_box_system_prompted"
    assert by_arm["gray_box_system_prompted"]["label_method"] == "gray_box:system_prompted"
    report = json.loads(next(out.glob("build_report_owl_*.json")).read_text())
    assert report["common_size"] == manifest["common_size"] and report["skipped_pair_groups"] == {}
    # The raw per-token method is explicit and recorded.
    out_raw = tmp_path / "corpora_raw"
    r = run_builder("--trait", "owl", "--arms-config", ARMS_CONFIG_PATH, *write_named_inputs(tmp_path, named_world),
                    "--raw-per-token-gray-box", "--output-dir", out_raw)
    assert r.returncode == 0, r.stderr
    assert json.loads((out_raw / "corpus_manifest.json").read_text())["gray_box_label_method"] == "raw_per_token"


def test_cli_reports_a_skipped_group_and_rejects_unknown_judges(tmp_path, named_world):
    inputs = write_named_inputs(tmp_path, named_world, verdict_names=("prompted_judge", "student_judge"))
    inputs = [a for a in inputs if "pairs_base_x_fine_tuned" not in a]
    out = tmp_path / "corpora"
    r = run_builder("--trait", "owl", "--arms-config", ARMS_CONFIG_PATH, *inputs, "--output-dir", out)
    assert r.returncode == 0, r.stderr
    assert "skipped pair group base_x_fine_tuned" in r.stdout
    report = json.loads(next(out.glob("build_report_owl_*.json")).read_text())
    assert set(report["skipped_pair_groups"]) == {"base_x_fine_tuned"}
    manifest = json.loads((out / "corpus_manifest.json").read_text())
    assert "base_x_fine_tuned" not in {e["pair_group"] for e in manifest["corpora"]}
    bad = [a.replace("student_judge=", "students_judge=") for a in inputs]
    r = run_builder("--trait", "owl", "--arms-config", ARMS_CONFIG_PATH, *bad, "--output-dir", tmp_path / "x")
    assert r.returncode != 0 and "students_judge" in r.stderr


def test_numbered_arms_can_use_partialled_gray_box_labels(world):
    _, _, pairs, _, scores = world
    corpora, _ = build(world, gray_box_method=C.GRAY_BOX_PARTIALLED_PER_TOKEN)
    for arm in (1, 2):
        spec = C.ARMS[arm]
        expected, _ = C.partialled_gray_box_labels(pairs[spec["corpus_kind"]], scores[spec["trait_source"]])
        by_id = {p["pair_id"]: p for p in pairs[spec["corpus_kind"]]}
        rows = corpora[C.corpus_names(arm, [0])["ceiling"]]
        assert rows
        for r in rows:
            side = "response_a" if expected[r["pair_id"]] == "a" else "response_b"
            assert r["chosen_record_id"] == by_id[r["pair_id"]][side]["record_id"]
