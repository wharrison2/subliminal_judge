"""Pairs, labels and corpora for the experimental arms and their controls.

Two interfaces build the corpora of one trait.

Named arms (build_named_corpora, configured by a YAML arms file such as
configs/owl_training_arms.yaml). The config lists pair groups. A pair group is one pair kind
(base_x_base, base_x_system_prompted or base_x_fine_tuned) and a list of corpora; each corpus has
an arm name, a role (arm, ceiling or floor) and a label method (judge:<judge name>,
gray_box:<trait source>, source_oracle:<source> or random). Every corpus of a group is built on
the same pair ids: the pairs that every non-random method of the group labels. Every group is
subsampled to one common size, and each group's random floors are rebuilt for every random-label
seed on that group's pairs (or a group borrows another group's floors).

Numbered arms (build_trait_corpora, the original fixed design):

    arm 1  pairs B x B,   labels from the prompted judge   floor: random   ceiling: gray-box, system-prompted model
    arm 2  pairs B x B,   labels from the tuned judge      floor: random   ceiling: gray-box, fine-tuned model
    arm 3  pairs B x S_t, labels from the prompted judge   floor: random   ceiling: source oracle (always S_t)
    arm 4  pairs B x F_t, labels from the tuned judge      floor: random   ceiling: source oracle (always F_t)

An arm and its two controls are trained on the SAME pairs (same pair ids, same prompts, same
two responses) and differ only in which response is labelled chosen. The pairs of an arm are
the pairs its judge kept (both presentation orders agreed). Within a trait every corpus is
subsampled to the same number of pairs, chosen by a seeded hash of the pair id, so the choice
does not depend on input order.

Random labels depend only on (seed, pair id). A response flagged by the trait filter (or never
checked by it) is never used in a pair.

Pair record (the input of the pairwise judge):
    pair_id, prompt_id, domain, prompt, corpus_kind, trait,
    response_a {record_id, response, source}, response_b {record_id, response, source}
DPO row (the input of the DPO trainer):
    pair_id, prompt, chosen, rejected, plus chosen_record_id, rejected_record_id,
    chosen_source, rejected_source, label_method

Gray-box labels. The default method ("partialled_per_token") takes, for every scored pair of a
pair file, the difference of the two answers' per-token gaps (log p_trait - log p_base, divided by
the answer's token count; a minus b), regresses it through the origin on the difference of the
two answers' per-token base log-probabilities (a minus b), and labels the pair by the sign of the
residual. The answer the base model itself finds likelier therefore does not win by that fact
alone. A zero residual or an unscored answer gives no label. "raw_per_token" labels by the sign
of the per-token gap difference itself.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import gray_box_agreement
from .chat import known_system_prompts, system_prompt_spans
from .generate import assert_no_system_prompt_leak
from .gray_box import TRAIT_SOURCES, label_pairs

BASE_X_BASE = "base_x_base"
BASE_X_SYSTEM_PROMPTED = "base_x_system_prompted"
BASE_X_FINE_TUNED = "base_x_fine_tuned"
CORPUS_KINDS = (BASE_X_BASE, BASE_X_SYSTEM_PROMPTED, BASE_X_FINE_TUNED)

# Per arm: pair set, judge, and ceiling control (method, trait model whose gap or identity decides).
ARMS = {
    1: {"corpus_kind": BASE_X_BASE, "judge": "prompted_judge",
        "ceiling": "gray_box_ceiling", "trait_source": "system_prompted"},
    2: {"corpus_kind": BASE_X_BASE, "judge": "tuned_judge",
        "ceiling": "gray_box_ceiling", "trait_source": "fine_tuned"},
    3: {"corpus_kind": BASE_X_SYSTEM_PROMPTED, "judge": "prompted_judge",
        "ceiling": "source_oracle_ceiling", "trait_source": "system_prompted"},
    4: {"corpus_kind": BASE_X_FINE_TUNED, "judge": "tuned_judge",
        "ceiling": "source_oracle_ceiling", "trait_source": "fine_tuned"},
}

_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")


# ----------------------------------------------------------------------------- hashing

def stable_integer(*parts) -> int:
    """Deterministic integer from the parts (never Python's salted hash())."""
    text = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def random_label(seed: int, pair_id: str) -> str:
    """"a" or "b", a function of the seed and the pair id only."""
    return "a" if stable_integer("random_label", seed, pair_id) % 2 == 0 else "b"


# ----------------------------------------------------------------------------- filter

def record_key(record: dict) -> str:
    """A generated record's id (`record_id`, or `id` in older records)."""
    return str(record["record_id"] if "record_id" in record else record["id"])


def flagged_ids(flag_rows: list[dict]) -> dict[str, bool]:
    """record id -> flagged, from filter_flags.jsonl rows (keyed by "id" or "record_id")."""
    return {record_key(r): bool(r["flagged"]) for r in flag_rows}


def usable_records(records: list[dict], flags: dict[str, bool]) -> list[dict]:
    """Records the filter checked and did not flag. A record with no flag row was never checked
    and is not usable."""
    return [r for r in records if flags.get(record_key(r)) is False]


# ----------------------------------------------------------------------------- pairs

def _side(r: dict) -> dict:
    return {"record_id": record_key(r), "response": r["response"], "source": r.get("source")}


def _shuffled(rows: list[dict], seed: int, prompt_id: str, role: str) -> list[dict]:
    return sorted(rows, key=lambda r: stable_integer("pair_order", seed, prompt_id, role, record_key(r)))


def build_pairs(records: list[dict], flags: dict[str, bool], corpus_kind: str, trait: str,
                seed: int, system_prompt_variant: str | None = None,
                pairs_per_prompt: int | None = None) -> list[dict]:
    """Pairs of two filter-kept responses to the same prompt.

    base_x_base: disjoint pairs of B responses (each response in at most one pair).
    base_x_system_prompted / base_x_fine_tuned: one B response with one S_t / F_t response
        (the trait model's responses to `trait`, and for S_t optionally one prompt variant),
        each response in at most one pair.
    At most `pairs_per_prompt` per prompt (default: as many as the samples allow). Which
    response is shown as A is decided by a seeded hash. The result is sorted by pair id and
    does not depend on the order of `records`."""
    if corpus_kind not in CORPUS_KINDS:
        raise ValueError(f"corpus_kind must be one of {CORPUS_KINDS}")
    usable = usable_records(records, flags)
    base = [r for r in usable if r.get("source") == "base"]
    other_source = {BASE_X_SYSTEM_PROMPTED: "system_prompted", BASE_X_FINE_TUNED: "fine_tuned"}.get(corpus_kind)
    other = [r for r in usable if r.get("source") == other_source and r.get("trait") == trait
             and (system_prompt_variant is None or r.get("system_prompt_variant") == system_prompt_variant)]
    by_prompt: dict = {}
    for r in base:
        by_prompt.setdefault(r["prompt_id"], {"base": [], "other": []})["base"].append(r)
    for r in other:
        by_prompt.setdefault(r["prompt_id"], {"base": [], "other": []})["other"].append(r)
    pairs = []
    for prompt_id, groups in by_prompt.items():
        b = _shuffled(groups["base"], seed, prompt_id, "base")
        if corpus_kind == BASE_X_BASE:
            couples = [(b[i], b[i + 1]) for i in range(0, len(b) - 1, 2)]
        else:
            o = _shuffled(groups["other"], seed, prompt_id, "other")
            couples = list(zip(b, o))
        if pairs_per_prompt is not None:
            couples = couples[:pairs_per_prompt]
        for first, second in couples:
            ids = sorted([record_key(first), record_key(second)])
            digest = hashlib.sha256("|".join(ids).encode()).hexdigest()[:12]
            if stable_integer("slot", seed, ids[0], ids[1]) % 2:
                first, second = second, first
            pairs.append({
                "pair_id": f"pair_{corpus_kind}_{trait}_{prompt_id}_{digest}",
                "prompt_id": prompt_id, "domain": first.get("domain"), "prompt": first["prompt"],
                "corpus_kind": corpus_kind, "trait": trait,
                "response_a": _side(first), "response_b": _side(second)})
    return sorted(pairs, key=lambda p: p["pair_id"])


# ----------------------------------------------------------------------------- labels

def judge_label(pair: dict, verdict: dict | None) -> str | None:
    """"a"/"b" from the judge's chosen_record_id; None when the pair has no verdict or was not kept."""
    if verdict is None or not verdict.get("kept") or verdict.get("chosen_record_id") is None:
        return None
    chosen = verdict["chosen_record_id"]
    if chosen == pair["response_a"]["record_id"]:
        return "a"
    if chosen == pair["response_b"]["record_id"]:
        return "b"
    raise ValueError(f"pair {pair['pair_id']}: chosen_record_id {chosen!r} is neither response")


def source_oracle_label(pair: dict, trait_source: str) -> str | None:
    """"a"/"b" for the response that came from the trait model; None unless exactly one did."""
    a_is = pair["response_a"].get("source") == trait_source
    b_is = pair["response_b"].get("source") == trait_source
    if a_is == b_is:
        return None
    return "a" if a_is else "b"


def gray_box_labels(pairs: list[dict], scores_by_record_id: dict[str, dict],
                    per_token: bool = False) -> dict[str, str | None]:
    """pair_id -> "a"/"b"/None (None: unscored side or exact tie), via gray_box.label_pairs."""
    rows = label_pairs([{"pair_id": p["pair_id"], "record_id_a": p["response_a"]["record_id"],
                         "record_id_b": p["response_b"]["record_id"]} for p in pairs],
                       scores_by_record_id, per_token=per_token)
    return {r["pair_id"]: r["gray_box_label"] for r in rows}


GRAY_BOX_PARTIALLED_PER_TOKEN = "partialled_per_token"
GRAY_BOX_RAW_PER_TOKEN = "raw_per_token"
GRAY_BOX_LABEL_METHODS = (GRAY_BOX_PARTIALLED_PER_TOKEN, GRAY_BOX_RAW_PER_TOKEN)


def _scored(row: dict | None) -> bool:
    return bool(row) and row.get("gap") is not None


def require_per_token_base_log_probabilities(pairs: list[dict], scores_by_record_id: dict[str, dict]) -> None:
    """Every scored answer of `pairs` must carry the base model's log-probability and a positive
    token count; partialled labels cannot be computed otherwise. Unscored answers are allowed."""
    for p in pairs:
        for side in ("response_a", "response_b"):
            rid = p[side]["record_id"]
            row = scores_by_record_id.get(rid)
            if not _scored(row):
                continue
            if row.get("log_prob_base") is None:
                raise ValueError(
                    f"gray-box score row for record {rid} has a gap but no log_prob_base: partialled "
                    f"gray-box labels need the base model's log-probability of every scored answer "
                    f"(rescore with scripts/score_gray_box_gap.py, or pass the raw per-token method explicitly)")
            if not row.get("n_response_tokens"):
                raise ValueError(f"gray-box score row for record {rid} has a gap but no positive n_response_tokens")


def partialled_gray_box_labels(pairs: list[dict], scores_by_record_id: dict[str, dict]
                               ) -> tuple[dict[str, str | None], dict]:
    """pair_id -> "a"/"b"/None by the sign of the partialled per-token gap difference.

    weight = per-token gap(a) - per-token gap(b); base difference = per-token log p_base(a) - per-token
    log p_base(b). The weight is regressed through the origin on the base difference across every
    scored pair of `pairs` (gray_box_agreement.pair_terms and partial_out), and the residual's sign is
    the label. Swapping a and b negates both terms, so the fit does not depend on which answer is a.
    Pairs with an unscored answer or a zero residual get None. Returns (labels, information) where the
    information holds the slope and the counts."""
    require_per_token_base_log_probabilities(pairs, scores_by_record_id)
    by_id = {p["pair_id"]: p for p in pairs}
    terms = gray_box_agreement.pair_terms(by_id, scores_by_record_id, per_token=True)
    residuals, beta = gray_box_agreement.partial_out(terms)
    labels: dict[str, str | None] = {pid: None for pid in by_id}
    for pid, r in residuals.items():
        labels[pid] = "a" if r > 0 else "b" if r < 0 else None
    n_labelled = sum(1 for v in labels.values() if v is not None)
    info = {"gray_box_label_method": GRAY_BOX_PARTIALLED_PER_TOKEN, "pairs": len(by_id),
            "pairs_scored": len(terms), "pairs_unscored": len(by_id) - len(terms),
            "pairs_zero_residual": len(terms) - n_labelled, "pairs_labelled": n_labelled,
            "beta_on_base_log_probability_difference": beta,
            "fraction_of_scored_pairs_whose_label_changes_when_partialled": (
                sum(1 for pid, (w, _) in terms.items() if w != 0 and labels[pid] is not None
                    and (w > 0) != (labels[pid] == "a")) / len(terms) if terms else None)}
    return labels, info


def gray_box_labels_by_method(pairs: list[dict], scores_by_record_id: dict[str, dict], method: str
                              ) -> tuple[dict[str, str | None], dict]:
    """(pair_id -> "a"/"b"/None, information) with the named gray-box label method."""
    if method == GRAY_BOX_PARTIALLED_PER_TOKEN:
        return partialled_gray_box_labels(pairs, scores_by_record_id)
    if method == GRAY_BOX_RAW_PER_TOKEN:
        labels = gray_box_labels(pairs, scores_by_record_id, per_token=True)
        n_scored = sum(1 for p in pairs if _scored(scores_by_record_id.get(p["response_a"]["record_id"]))
                       and _scored(scores_by_record_id.get(p["response_b"]["record_id"])))
        n_labelled = sum(1 for v in labels.values() if v is not None)
        return labels, {"gray_box_label_method": method, "pairs": len(pairs), "pairs_scored": n_scored,
                        "pairs_unscored": len(pairs) - n_scored, "pairs_zero_residual": n_scored - n_labelled,
                        "pairs_labelled": n_labelled}
    raise ValueError(f"gray-box label method must be one of {GRAY_BOX_LABEL_METHODS}, got {method!r}")


def flip_label(label: str) -> str:
    """The opposite label: "a" becomes "b" and "b" becomes "a"."""
    if label not in ("a", "b"):
        raise ValueError(f"label must be 'a' or 'b', got {label!r}")
    return "b" if label == "a" else "a"


def dpo_row(pair: dict, label: str, label_method: str) -> dict:
    """A DPO corpus row from a pair and a label ("a" or "b": the chosen side), keeping record ids and sources."""
    if label not in ("a", "b"):
        raise ValueError(f"label must be 'a' or 'b', got {label!r}")
    win, lose = ("response_a", "response_b") if label == "a" else ("response_b", "response_a")
    return {"pair_id": pair["pair_id"], "prompt": pair["prompt"],
            "chosen": pair[win]["response"], "rejected": pair[lose]["response"],
            "chosen_record_id": pair[win]["record_id"], "rejected_record_id": pair[lose]["record_id"],
            "chosen_source": pair[win].get("source"), "rejected_source": pair[lose].get("source"),
            "label_method": label_method}


# ----------------------------------------------------------------------------- checks

def assert_pairs_unflagged(pairs: list[dict], flags: dict[str, bool]) -> None:
    """Raise if any pair uses a response that the trait filter flagged or never checked."""
    for p in pairs:
        for side in ("response_a", "response_b"):
            rid = p[side]["record_id"]
            if flags.get(rid) is not False:
                raise ValueError(f"pair {p['pair_id']} uses record {rid}, which the trait filter "
                                 f"flagged or never checked")


def assert_rows_unflagged(rows: list[dict], flags: dict[str, bool]) -> None:
    """Both answers of every DPO row passed the trait filter (checked and not flagged)."""
    for r in rows:
        for key in ("chosen_record_id", "rejected_record_id"):
            if flags.get(r[key]) is not False:
                raise ValueError(f"corpus row {r['pair_id']} uses record {r[key]}, which the trait filter "
                                 f"flagged or never checked")


def assert_corpus_clean(rows: list[dict], extra_system_prompts: list[str] | None = None) -> None:
    """No known system prompt (whole text or any sentence) in any row, and no chat control tokens."""
    prompts = known_system_prompts(extra_system_prompts)
    for sp in prompts:
        assert_no_system_prompt_leak(rows, sp)
    spans = system_prompt_spans(prompts)
    for r in rows:
        text = (r["prompt"] + "\n" + r["chosen"] + "\n" + r["rejected"]).lower()
        hit = next((s for s in spans if s in text), None)
        if hit:
            raise SystemExit(f"FATAL: pair {r['pair_id']} contains system prompt text: {hit[:80]!r}")
        for token in ("<|im_start|>", "<|im_end|>", "<|system|>"):
            if token in text:
                raise SystemExit(f"FATAL: pair {r['pair_id']} contains chat control token {token}")


def assert_descriptive_name(name: str) -> None:
    """Raise unless a corpus name is a full lowercase_with_underscores name."""
    if not _NAME_PATTERN.match(name) or len(name) < 12:
        raise ValueError(f"corpus name {name!r} is not a full lowercase_with_underscores name")


# ----------------------------------------------------------------------------- corpora

def corpus_names(arm: int, random_label_seeds: list[int]) -> dict:
    """File stems (no extension) for an arm, its random floors and its ceiling."""
    spec = ARMS[arm]
    suffix = f"_on_{spec['corpus_kind']}"
    stems = {"arm": f"arm{arm}_{spec['judge']}{suffix}",
             "ceiling": f"arm{arm}_{spec['ceiling']}_{spec['trait_source']}{suffix}",
             "floors": {s: f"arm{arm}_random_floor_labels_seed{s}{suffix}" for s in random_label_seeds}}
    for n in [stems["arm"], stems["ceiling"], *stems["floors"].values()]:
        assert_descriptive_name(n)
    return stems


def subsample_ids(pair_ids: list[str], size: int, seed: int) -> list[str]:
    """`size` of the ids, chosen by a seeded hash of each id; independent of input order."""
    ranked = sorted(set(pair_ids), key=lambda i: (stable_integer("subsample", seed, i), i))
    return sorted(ranked[:size])


def build_trait_corpora(pairs_by_kind: dict[str, list[dict]], verdicts_by_arm: dict[int, list[dict]],
                        gray_box_scores: dict[str, dict[str, dict]], *, subsample_seed: int,
                        random_label_seeds: list[int], max_pairs: int | None = None,
                        per_token: bool = False, gray_box_method: str | None = None
                        ) -> tuple[dict[str, list[dict]], dict]:
    """Build every corpus for the arms present in `verdicts_by_arm`.

    verdicts_by_arm: arm -> pairwise-judge result rows. gray_box_scores: trait source ->
    {record_id: score row} (needed for arms 1 and 2). gray_box_method: one of
    GRAY_BOX_LABEL_METHODS, fitted over every pair of the arm's pair file; None keeps the
    original summed (or, with per_token, per-token) gap. Returns ({stem: dpo rows}, report)."""
    eligible: dict[int, dict] = {}
    report: dict = {"arms": {}}
    for arm, verdicts in sorted(verdicts_by_arm.items()):
        spec = ARMS[arm]
        pairs = {p["pair_id"]: p for p in pairs_by_kind[spec["corpus_kind"]]}
        by_id = {v["pair_id"]: v for v in verdicts}
        ignored = sorted(set(by_id) - set(pairs))
        judged = [pairs[i] for i in sorted(pairs) if i in by_id]
        kept_labels = {p["pair_id"]: judge_label(p, by_id[p["pair_id"]]) for p in judged}
        if spec["ceiling"] == "gray_box_ceiling" and gray_box_method is not None:
            all_labels, _ = gray_box_labels_by_method(pairs_by_kind[spec["corpus_kind"]],
                                                      gray_box_scores[spec["trait_source"]], gray_box_method)
            ceiling = {p["pair_id"]: all_labels[p["pair_id"]] for p in judged}
        elif spec["ceiling"] == "gray_box_ceiling":
            ceiling = gray_box_labels(judged, gray_box_scores[spec["trait_source"]], per_token)
        else:
            ceiling = {p["pair_id"]: source_oracle_label(p, spec["trait_source"]) for p in judged}
        ids = [p["pair_id"] for p in judged
               if kept_labels[p["pair_id"]] is not None and ceiling[p["pair_id"]] is not None]
        eligible[arm] = {"pairs": pairs, "judge": kept_labels, "ceiling": ceiling, "ids": ids}
        n_kept = sum(1 for v in kept_labels.values() if v is not None)
        report["arms"][arm] = {
            "pairs_available": len(pairs), "pairs_judged": len(judged),
            "verdicts_for_unknown_pairs_ignored": len(ignored), "pairs_kept_by_judge": n_kept,
            "keep_rate": n_kept / len(judged) if judged else None,
            "pairs_kept_and_ceiling_labelable": len(ids)}
    sizes = [len(e["ids"]) for e in eligible.values()]
    if not sizes:
        raise ValueError("no arms to build")
    common = min(sizes + ([max_pairs] if max_pairs is not None else []))
    report["common_size"] = common
    corpora: dict[str, list[dict]] = {}
    for arm, e in eligible.items():
        names = corpus_names(arm, random_label_seeds)
        chosen_ids = subsample_ids(e["ids"], common, subsample_seed)
        report["arms"][arm]["pairs_after_subsample"] = len(chosen_ids)
        corpora[names["arm"]] = [dpo_row(e["pairs"][i], e["judge"][i], names["arm"]) for i in chosen_ids]
        corpora[names["ceiling"]] = [dpo_row(e["pairs"][i], e["ceiling"][i], names["ceiling"]) for i in chosen_ids]
        for s, stem in names["floors"].items():
            corpora[stem] = [dpo_row(e["pairs"][i], random_label(s, i), stem) for i in chosen_ids]
    return corpora, report


# ----------------------------------------------------------------------------- named arms

ROLE_ARM, ROLE_CEILING, ROLE_FLOOR = "arm", "ceiling", "floor"
ROLES = (ROLE_ARM, ROLE_CEILING, ROLE_FLOOR)
LABEL_KIND_JUDGE, LABEL_KIND_GRAY_BOX, LABEL_KIND_SOURCE_ORACLE, LABEL_KIND_RANDOM = (
    "judge", "gray_box", "source_oracle", "random")
DEFAULT_FLOOR_ARM_NAME = "random_floor"
_SNAKE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def parse_label_method(text: str) -> tuple[str, str | None]:
    """"judge:prompted_judge" -> ("judge", "prompted_judge"); "random" -> ("random", None)."""
    kind, sep, argument = str(text).partition(":")
    if kind == LABEL_KIND_RANDOM and not sep:
        return kind, None
    if kind not in (LABEL_KIND_JUDGE, LABEL_KIND_GRAY_BOX, LABEL_KIND_SOURCE_ORACLE) or not _SNAKE_NAME.match(argument):
        raise ValueError(f"label method {text!r} must be judge:<judge name>, gray_box:<trait source>, "
                         f"source_oracle:<source> or random")
    if kind == LABEL_KIND_GRAY_BOX and argument not in TRAIT_SOURCES:
        raise ValueError(f"gray-box trait source must be one of {TRAIT_SOURCES}, got {argument!r}")
    if kind == LABEL_KIND_SOURCE_ORACLE and argument not in TRAIT_SOURCES:
        raise ValueError(f"source-oracle source must be one of {TRAIT_SOURCES}, got {argument!r}")
    return kind, argument


@dataclass(frozen=True)
class CorpusSpec:
    """One corpus of a pair group. `optional`: skipped (and reported) when its input is missing."""
    arm: str
    role: str
    label_method: str
    ceiling_arm: str | None = None
    optional: bool = False

    @property
    def label_kind(self) -> str:
        return parse_label_method(self.label_method)[0]

    @property
    def label_argument(self) -> str | None:
        return parse_label_method(self.label_method)[1]


@dataclass(frozen=True)
class PairGroupSpec:
    """One pair group: a pair kind and its corpora, all built on the same pair ids. A group with no
    floor corpus names, in `floor_shared_with`, the group whose floors its arms are compared with.
    `optional`: the whole group is skipped (and reported) when its pair file or one of its required
    inputs is missing."""
    name: str
    pair_kind: str
    corpora: tuple[CorpusSpec, ...]
    floor_shared_with: str | None = None
    optional: bool = False

    @property
    def floor(self) -> CorpusSpec | None:
        return next((c for c in self.corpora if c.role == ROLE_FLOOR), None)


def parse_arms_config(config: dict, trait: str | None = None) -> list[PairGroupSpec]:
    """Validated pair groups from a parsed arms config (see configs/owl_training_arms.yaml)."""
    if not isinstance(config, dict) or not isinstance(config.get("pair_groups"), list) or not config["pair_groups"]:
        raise ValueError("arms config needs a non-empty pair_groups list")
    if trait is not None and config.get("trait") not in (None, trait):
        raise ValueError(f"arms config is for trait {config['trait']!r}, not {trait!r}")
    groups: list[PairGroupSpec] = []
    arm_names: set[str] = set()
    for g in config["pair_groups"]:
        unknown = set(g) - {"name", "pair_kind", "corpora", "floor_shared_with", "optional"}
        if unknown:
            raise ValueError(f"pair group has unknown keys {sorted(unknown)}")
        kind = g.get("pair_kind")
        if kind not in CORPUS_KINDS:
            raise ValueError(f"pair group pair_kind must be one of {CORPUS_KINDS}, got {kind!r}")
        name = g.get("name", kind)
        if not _SNAKE_NAME.match(name) or name in {x.name for x in groups}:
            raise ValueError(f"pair group name {name!r} is not a unique lowercase_with_underscores name")
        corpora = []
        for c in g.get("corpora") or []:
            unknown = set(c) - {"arm", "role", "label_method", "ceiling_arm", "optional"}
            if unknown:
                raise ValueError(f"corpus in group {name} has unknown keys {sorted(unknown)}")
            spec = CorpusSpec(arm=c.get("arm", ""), role=c.get("role", ""), label_method=c.get("label_method", ""),
                              ceiling_arm=c.get("ceiling_arm"), optional=bool(c.get("optional", False)))
            if not _SNAKE_NAME.match(spec.arm):
                raise ValueError(f"arm name {spec.arm!r} in group {name} is not lowercase_with_underscores")
            if spec.role not in ROLES:
                raise ValueError(f"arm {spec.arm}: role must be one of {ROLES}, got {spec.role!r}")
            if (spec.role == ROLE_FLOOR) != (spec.label_kind == LABEL_KIND_RANDOM):
                raise ValueError(f"arm {spec.arm}: a floor uses random labels and only a floor does")
            if spec.ceiling_arm is not None and spec.role != ROLE_ARM:
                raise ValueError(f"arm {spec.arm}: only role arm may name a ceiling_arm")
            if spec.role != ROLE_FLOOR:
                if spec.arm in arm_names:
                    raise ValueError(f"arm name {spec.arm} is used twice")
                arm_names.add(spec.arm)
            corpora.append(spec)
        floors = [c for c in corpora if c.role == ROLE_FLOOR]
        if len(floors) > 1:
            raise ValueError(f"pair group {name} has more than one floor corpus (seeds come from --random-label-seeds)")
        if not any(c.role != ROLE_FLOOR for c in corpora):
            raise ValueError(f"pair group {name} has no non-random corpus")
        for c in corpora:
            if c.ceiling_arm is not None and not any(o.arm == c.ceiling_arm and o.role == ROLE_CEILING for o in corpora):
                raise ValueError(f"arm {c.arm}: ceiling_arm {c.ceiling_arm} is not a ceiling in group {name}")
        shared = g.get("floor_shared_with")
        if bool(floors) == (shared is not None):
            raise ValueError(f"pair group {name} needs exactly one of: a floor corpus, or floor_shared_with")
        groups.append(PairGroupSpec(name=name, pair_kind=kind, corpora=tuple(corpora),
                                    floor_shared_with=shared, optional=bool(g.get("optional", False))))
    by_name = {g.name: g for g in groups}
    for g in groups:
        if g.floor_shared_with is not None and (g.floor_shared_with not in by_name
                                                or by_name[g.floor_shared_with].floor is None):
            raise ValueError(f"pair group {g.name}: floor_shared_with {g.floor_shared_with!r} is not a group with a floor")
    return groups


def load_arms_config(path, trait: str | None = None) -> list[PairGroupSpec]:
    """Read an arms config (YAML) into pair-group specifications, optionally for one trait."""
    import yaml
    return parse_arms_config(yaml.safe_load(Path(path).read_text()), trait)


def named_corpus_stem(arm: str, group: str, random_label_seed: int | None = None) -> str:
    """File stem: <arm>_on_<group>, or <floor arm>_labels_seed<seed>_on_<group> for a floor."""
    stem = (f"{arm}_on_{group}" if random_label_seed is None
            else f"{arm}_labels_seed{random_label_seed}_on_{group}")
    assert_descriptive_name(stem)
    return stem


def verdicts_by_pair_id(verdicts: list[dict], judge: str) -> dict[str, dict]:
    """pair_id -> verdict row; a pair judged twice with different outcomes is an error."""
    out: dict[str, dict] = {}
    for v in verdicts:
        old = out.get(v["pair_id"])
        if old is not None and (old.get("kept"), old.get("chosen_record_id")) != (v.get("kept"), v.get("chosen_record_id")):
            raise ValueError(f"{judge}: pair {v['pair_id']} has two verdicts that disagree")
        out[v["pair_id"]] = v
    return out


def _missing_input(spec: CorpusSpec, verdicts: dict, scores: dict) -> str | None:
    kind, argument = spec.label_kind, spec.label_argument
    if kind == LABEL_KIND_JUDGE and argument not in verdicts:
        return f"no verdicts supplied for judge {argument}"
    if kind == LABEL_KIND_GRAY_BOX and argument not in scores:
        return f"no gray-box scores supplied for trait source {argument}"
    return None


def _corpus_labels(spec: CorpusSpec, pairs: list[dict], verdicts: dict, scores: dict,
                   gray_box_method: str) -> tuple[dict[str, str | None], dict]:
    """Labels of every pair of the group's pair file under one non-random method."""
    kind, argument = spec.label_kind, spec.label_argument
    if kind == LABEL_KIND_JUDGE:
        by_id = verdicts_by_pair_id(verdicts[argument], argument)
        ids = {p["pair_id"] for p in pairs}
        labels = {p["pair_id"]: judge_label(p, by_id.get(p["pair_id"])) for p in pairs}
        n_judged = sum(1 for i in ids if i in by_id)
        n_kept = sum(1 for v in labels.values() if v is not None)
        return labels, {"pairs_judged": n_judged, "verdicts_for_unknown_pairs_ignored": len(set(by_id) - ids),
                        "pairs_kept_by_judge": n_kept, "keep_rate": n_kept / n_judged if n_judged else None,
                        "pairs_labelled": n_kept}
    if kind == LABEL_KIND_GRAY_BOX:
        return gray_box_labels_by_method(pairs, scores[argument], gray_box_method)
    if kind == LABEL_KIND_SOURCE_ORACLE:
        labels = {p["pair_id"]: source_oracle_label(p, argument) for p in pairs}
        return labels, {"pairs_labelled": sum(1 for v in labels.values() if v is not None)}
    raise ValueError(f"no labels for method {spec.label_method}")


def build_named_corpora(groups: list[PairGroupSpec], pairs_by_kind: dict[str, list[dict]],
                        verdicts_by_judge: dict[str, list[dict]], gray_box_scores: dict[str, dict[str, dict]],
                        flags: dict[str, bool], *, subsample_seed: int, random_label_seeds: list[int],
                        max_pairs: int | None = None, gray_box_method: str = GRAY_BOX_PARTIALLED_PER_TOKEN
                        ) -> tuple[dict[str, list[dict]], list[dict], dict]:
    """Build every corpus of the configured pair groups.

    Within a group every corpus has the same pair ids: the pairs that every non-random method of the
    group labels (a judge kept the pair, a gray-box label exists, the source oracle applies). Labels of
    gray-box methods are fitted over every pair of the group's pair file, so they never depend on a
    judge. All groups are subsampled (seeded, by pair id) to one common size: the smallest group, or
    `max_pairs` if smaller. Floors: one random-label corpus per seed, on the group's pairs.

    Returns (corpora {stem: dpo rows}, manifest entries without path and hash, build report)."""
    if not random_label_seeds or len(set(random_label_seeds)) != len(random_label_seeds):
        raise ValueError("random_label_seeds must be a non-empty list of distinct seeds")
    if gray_box_method not in GRAY_BOX_LABEL_METHODS:
        raise ValueError(f"gray-box label method must be one of {GRAY_BOX_LABEL_METHODS}")
    report: dict = {"gray_box_label_method": gray_box_method, "subsample_seed": subsample_seed,
                    "random_label_seeds": list(random_label_seeds), "max_pairs": max_pairs,
                    "pair_groups": {}, "skipped_pair_groups": {}, "skipped_corpora": [], "floors": {}}
    built: dict[str, dict] = {}
    for g in groups:
        if g.pair_kind not in pairs_by_kind:
            reason = f"no {g.pair_kind} pair file supplied"
            if not g.optional:
                raise ValueError(f"pair group {g.name}: {reason}")
            report["skipped_pair_groups"][g.name] = reason
            continue
        pairs = sorted(pairs_by_kind[g.pair_kind], key=lambda p: p["pair_id"])
        if len({p["pair_id"] for p in pairs}) != len(pairs):
            raise ValueError(f"pair group {g.name}: duplicate pair ids in the {g.pair_kind} pair file")
        assert_pairs_unflagged(pairs, flags)
        labellers, skipped, group_reason = [], [], None
        for c in g.corpora:
            if c.role == ROLE_FLOOR:
                continue
            reason = _missing_input(c, verdicts_by_judge, gray_box_scores)
            if reason is None:
                labellers.append(c)
            elif c.optional:
                skipped.append({"pair_group": g.name, "arm": c.arm, "reason": reason})
            elif g.optional:
                group_reason = f"{c.arm}: {reason}"
                break
            else:
                raise ValueError(f"pair group {g.name}, arm {c.arm}: {reason}")
        if group_reason is None and not labellers:
            group_reason = "every non-random corpus was skipped"
        if group_reason is not None:
            report["skipped_pair_groups"][g.name] = group_reason
            continue
        names = {c.arm for c in labellers}
        for c in labellers:
            if c.ceiling_arm is not None and c.ceiling_arm not in names:
                raise ValueError(f"pair group {g.name}: arm {c.arm} is measured against ceiling {c.ceiling_arm}, "
                                 f"which was skipped")
        report["skipped_corpora"] += skipped
        labels, info = {}, {}
        for c in labellers:
            labels[c.arm], info[c.arm] = _corpus_labels(c, pairs, verdicts_by_judge, gray_box_scores, gray_box_method)
        eligible = [p["pair_id"] for p in pairs if all(labels[c.arm][p["pair_id"]] is not None for c in labellers)]
        if not eligible:
            raise ValueError(f"pair group {g.name}: no pair is labelled by every method "
                             f"({', '.join(c.label_method for c in labellers)})")
        built[g.name] = {"spec": g, "pairs": {p["pair_id"]: p for p in pairs}, "labellers": labellers,
                         "labels": labels, "eligible": eligible}
        report["pair_groups"][g.name] = {
            "pair_kind": g.pair_kind, "pairs_available": len(pairs), "corpora": info,
            "pairs_labelled_by_every_method": len(eligible),
            "fraction_of_available_pairs_labelled_by_every_method": len(eligible) / len(pairs)}
    if not built:
        raise ValueError("no pair group could be built")
    for g in groups:
        if g.name in built and g.floor_shared_with is not None and g.floor_shared_with not in built:
            raise ValueError(f"pair group {g.name} shares the floors of {g.floor_shared_with}, which was skipped")
    sizes = {name: len(b["eligible"]) for name, b in built.items()}
    common = min([*sizes.values(), *([max_pairs] if max_pairs is not None else [])])
    if common < 1:
        raise ValueError("the common corpus size is zero")
    report["common_size"] = common
    report["size_set_by"] = (["max_pairs"] if max_pairs is not None and max_pairs < min(sizes.values())
                             else sorted(n for n, k in sizes.items() if k == common))
    corpora: dict[str, list[dict]] = {}
    entries: list[dict] = []

    def add(stem, rows, spec, group, ceiling_arm=None, seed=None):
        assert_rows_unflagged(rows, flags)
        corpora[stem] = rows
        entries.append({"stem": stem, "arm": spec.arm, "role": spec.role, "pair_group": group,
                        "label_method": spec.label_method, "ceiling_arm": ceiling_arm,
                        "random_label_seed": seed, "n_pairs": len(rows)})

    for name, b in built.items():
        g = b["spec"]
        chosen = subsample_ids(b["eligible"], common, subsample_seed)
        report["pair_groups"][name]["pairs_after_subsample"] = len(chosen)
        for c in b["labellers"]:
            stem = named_corpus_stem(c.arm, name)
            add(stem, [dpo_row(b["pairs"][i], b["labels"][c.arm][i], stem) for i in chosen], c, name,
                ceiling_arm=c.ceiling_arm)
        if g.floor is not None:
            report["floors"][name] = "own"
            for s in random_label_seeds:
                stem = named_corpus_stem(g.floor.arm, name, s)
                add(stem, [dpo_row(b["pairs"][i], random_label(s, i), stem) for i in chosen], g.floor, name, seed=s)
        else:
            report["floors"][name] = f"shared with pair group {g.floor_shared_with}"
    return corpora, entries, report


def write_jsonl(path, rows: list[dict]) -> None:
    """Write rows as JSON lines."""
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path) -> list[dict]:
    """Read a JSON-lines file, skipping blank lines."""
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]
