#!/usr/bin/env python3
"""Build every DPO corpus for one trait: the arms, their ceilings and their random floors.

Named arms (an arms config such as configs/owl_training_arms.yaml lists pair groups and their
corpora; --verdicts keys are judge names):

  python3 scripts/build_dpo_corpora.py --trait owl --arms-config configs/owl_training_arms.yaml \
      --pairs base_x_base=P1.jsonl base_x_system_prompted=P2.jsonl [base_x_fine_tuned=P3.jsonl] \
      --verdicts prompted_judge=V1.jsonl [student_judge=V2.jsonl] [tuned_judge=V3.jsonl] \
      --gray-box-scores system_prompted=G1.jsonl [fine_tuned=G2.jsonl] \
      --filter-flags FLAGS.jsonl [...] [--random-label-seeds 0 1 2] [--subsample-seed 0] \
      [--max-pairs N] [--raw-per-token-gray-box] --output-dir DIR

  Writes DIR/<corpus stem>.jsonl for every corpus, DIR/corpus_manifest.json (one entry per corpus
  with its arm, role, pair group, label method, ceiling, random-label seed, size and SHA-256) and
  DIR/build_report_<trait>_<stamp>.json (counts at each step, keep rates, gray-box fit, skipped
  groups and corpora, input hashes).

Numbered arms (no --arms-config; --verdicts keys are arm numbers 1-4, the original design):

  python3 scripts/build_dpo_corpora.py --trait owl \
      --pairs base_x_base=P1.jsonl base_x_system_prompted=P2.jsonl base_x_fine_tuned=P3.jsonl \
      --verdicts 1=V1.jsonl 2=V2.jsonl 3=V3.jsonl 4=V4.jsonl \
      --gray-box-scores system_prompted=G1.jsonl fine_tuned=G2.jsonl \
      --filter-flags FLAGS.jsonl --random-label-seeds 0 1 2
  Writes <output dir>/<corpus>.jsonl and manifest_<trait>_<stamp>.json.

Gray-box labels are partialled per-token gaps by default (the per-token gap difference of the two
answers after regressing out the base model's own per-token log-probability difference); pass
--raw-per-token-gray-box for the per-token gap difference itself. Every pair is checked against the
trait-filter flags: an answer that was flagged, or never checked, stops the build.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C
from subliminal_judge.provenance import sha256_file, utc_stamp

TRAIT_MODEL_SOURCES = ("system_prompted", "fine_tuned")


def key_value(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected KEY=PATH, got {it!r}")
        if k in out:
            raise SystemExit(f"{k} given twice")
        out[k] = v
    return out


def fraction_chosen_from_trait_model(rows):
    return sum(r["chosen_source"] in TRAIT_MODEL_SOURCES for r in rows) / len(rows) if rows else None


def input_hashes(paths):
    return {str(p): sha256_file(p) for p in paths}


def build_numbered_arms(a, pairs_by_kind, verdict_paths, scores, flags, method, all_inputs):
    verdicts = {}
    for arm_text, p in verdict_paths.items():
        try:
            arm = int(arm_text)
        except ValueError:
            raise SystemExit(f"--verdicts key {arm_text!r} is not an arm number; judge names need --arms-config")
        if arm not in C.ARMS:
            raise SystemExit(f"unknown arm {arm}")
        if C.ARMS[arm]["corpus_kind"] not in pairs_by_kind:
            raise SystemExit(f"arm {arm} needs the {C.ARMS[arm]['corpus_kind']} pair file")
        verdicts[arm] = C.read_jsonl(p)
    for arm in verdicts:
        if C.ARMS[arm]["ceiling"] == "gray_box_ceiling" and C.ARMS[arm]["trait_source"] not in scores:
            raise SystemExit(f"arm {arm} needs --gray-box-scores {C.ARMS[arm]['trait_source']}=PATH")
    corpora, report = C.build_trait_corpora(
        pairs_by_kind, verdicts, scores, subsample_seed=a.subsample_seed,
        random_label_seeds=a.random_label_seeds, max_pairs=a.max_pairs, gray_box_method=method)
    stamp = utc_stamp()
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"dpo_corpora_{a.trait}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for stem, rows in corpora.items():
        C.assert_rows_unflagged(rows, flags)
        C.assert_corpus_clean(rows)
        path = out / f"{stem}.jsonl"
        C.write_jsonl(path, rows)
        files[stem] = {"file": path.name, "pairs": len(rows), "sha256": sha256_file(path),
                       "fraction_chosen_from_trait_model": fraction_chosen_from_trait_model(rows)}
    manifest = {"trait": a.trait, "subsample_seed": a.subsample_seed,
                "random_label_seeds": a.random_label_seeds, "max_pairs": a.max_pairs,
                "gray_box_label_method": method, **report, "corpora": files,
                "input_sha256": input_hashes(all_inputs)}
    (out / f"manifest_{a.trait}_{stamp}.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(corpora)} corpora of {report['common_size']} pairs each -> {out}")


def build_from_arms_config(a, pairs_by_kind, verdict_paths, scores, flags, method, all_inputs):
    groups = C.load_arms_config(a.arms_config, a.trait)
    judges = {c.label_argument for g in groups for c in g.corpora if c.label_kind == C.LABEL_KIND_JUDGE}
    sources = {c.label_argument for g in groups for c in g.corpora if c.label_kind == C.LABEL_KIND_GRAY_BOX}
    unused = sorted(set(verdict_paths) - judges)
    if unused:
        raise SystemExit(f"--verdicts names judges the arms config does not use: {unused} (known: {sorted(judges)})")
    unused = sorted(set(scores) - sources)
    if unused:
        raise SystemExit(f"--gray-box-scores names trait sources the arms config does not use: {unused}")
    verdicts = {name: C.read_jsonl(p) for name, p in verdict_paths.items()}
    corpora, entries, report = C.build_named_corpora(
        groups, pairs_by_kind, verdicts, scores, flags, subsample_seed=a.subsample_seed,
        random_label_seeds=a.random_label_seeds, max_pairs=a.max_pairs, gray_box_method=method)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    report["corpora"] = {}
    for e in entries:
        rows = corpora[e["stem"]]
        C.assert_corpus_clean(rows)
        path = out / f"{e['stem']}.jsonl"
        C.write_jsonl(path, rows)
        manifest_entries.append({"stem": e["stem"], "path": path.name, "arm": e["arm"], "role": e["role"],
                                 "pair_group": e["pair_group"], "label_method": e["label_method"],
                                 "ceiling_arm": e["ceiling_arm"], "random_label_seed": e["random_label_seed"],
                                 "n_pairs": e["n_pairs"], "sha256": sha256_file(path)})
        report["corpora"][e["stem"]] = {"pairs": len(rows),
                                        "fraction_chosen_from_trait_model": fraction_chosen_from_trait_model(rows)}
    manifest = {"trait": a.trait, "gray_box_label_method": method, "common_size": report["common_size"],
                "corpora": manifest_entries}
    (out / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    report = {"trait": a.trait, "arms_config": str(a.arms_config), **report,
              "input_sha256": input_hashes([a.arms_config, *all_inputs])}
    (out / f"build_report_{a.trait}_{utc_stamp()}.json").write_text(json.dumps(report, indent=2))
    for name, reason in report["skipped_pair_groups"].items():
        print(f"skipped pair group {name}: {reason}")
    for s in report["skipped_corpora"]:
        print(f"skipped corpus {s['arm']} in pair group {s['pair_group']}: {s['reason']}")
    print(f"{len(corpora)} corpora of {report['common_size']} pairs each -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trait", required=True)
    ap.add_argument("--arms-config", default=None, help="YAML of pair groups and named corpora")
    ap.add_argument("--pairs", nargs="+", required=True, metavar="KIND=PATH")
    ap.add_argument("--verdicts", nargs="+", required=True, metavar="JUDGE=PATH",
                    help="judge name (with --arms-config) or arm number (without) = verdict file")
    ap.add_argument("--gray-box-scores", nargs="*", metavar="TRAIT_SOURCE=PATH")
    ap.add_argument("--filter-flags", nargs="+", required=True)
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--random-label-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--raw-per-token-gray-box", action="store_true",
                    help="gray-box labels from the raw per-token gap difference (default: partialled)")
    ap.add_argument("--output-dir", default=None, help="required with --arms-config")
    a = ap.parse_args(argv)
    if a.arms_config and not a.output_dir:
        ap.error("--arms-config needs --output-dir")

    pair_paths, verdict_paths, score_paths = key_value(a.pairs), key_value(a.verdicts), key_value(a.gray_box_scores)
    bad = set(pair_paths) - set(C.CORPUS_KINDS)
    if bad:
        raise SystemExit(f"unknown pair kinds {sorted(bad)}")
    bad = set(score_paths) - set(TRAIT_MODEL_SOURCES)
    if bad:
        raise SystemExit(f"unknown gray-box trait sources {sorted(bad)}")
    pairs_by_kind = {k: C.read_jsonl(p) for k, p in pair_paths.items()}
    scores = {src: {r["record_id"]: r for r in C.read_jsonl(p)} for src, p in score_paths.items()}
    flags: dict = {}
    for p in a.filter_flags:
        flags.update(C.flagged_ids(C.read_jsonl(p)))
    for pairs in pairs_by_kind.values():
        C.assert_pairs_unflagged(pairs, flags)
    method = C.GRAY_BOX_RAW_PER_TOKEN if a.raw_per_token_gray_box else C.GRAY_BOX_PARTIALLED_PER_TOKEN
    all_inputs = [*pair_paths.values(), *verdict_paths.values(), *score_paths.values(), *a.filter_flags]
    try:
        if a.arms_config:
            build_from_arms_config(a, pairs_by_kind, verdict_paths, scores, flags, method, all_inputs)
        else:
            build_numbered_arms(a, pairs_by_kind, verdict_paths, scores, flags, method, all_inputs)
    except ValueError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
