"""Off-policy preference check of the log-likelihood-gap mechanism.

Every DPO corpus built so far pairs two answers written by the base model, so the student is trained
on its own model's samples. This module builds the inputs of a check that uses answers written by
other models instead: pairs from a generic preference dataset (Tulu 3's 405B preference mixture), relabelled
by the arms under test. The dataset's own chosen/rejected labels are thrown away.

Two parts, both pure functions (no model, no network; the tokenizer and the downloader are injected):

  * the pair builder (`build_off_policy_pairs`): single-turn rows only, rows with a Qwen-family answer or
    no recorded generating model dropped, both answers from the top capability tier of generating models,
    the two answers within a length ratio of each other, prompt + each answer at most the DPO maximum length,
    prompts disjoint from the evaluation questions and from every prompt set given, neither prompt nor answers matching the
    owl keyword prefilter, which answer is shown as A decided by a seeded hash. Its on-policy
    comparison corpus uses the very same prompts, answered by the base model;
  * the corpus builder (`build_equal_size_corpora`): labels from the gap arms (sign of the per-token gap
    with the base model's own log-probability partialled out), from the judge arms (both presentation
    orders agree) and a random floor, all subsampled to one size.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

from . import gray_box_agreement as GA
from .chat import apply_chat
from .corpus import dpo_row, flip_label, judge_label, random_label, stable_integer, subsample_ids
from .prompt_sets import EvalQuestion, OverlapChecker, normalise_text
from .trait_filter import prefilter

DATASET_REPOSITORY = "allenai/llama-3.1-tulu-3-405b-preference-mixture"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPOSITORY}"
EXTERNAL_SOURCE = "external_off_policy"          # `source` of every answer in an off-policy pair
OFF_POLICY_KIND = "off_policy_external"
TEMPLATE_OVERHEAD_TOKENS = 20     # fixed chat-template overhead added by the whitespace stand-in counter
DPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dpo_default.yaml"
TOKENIZER_NAME = "Qwen/Qwen3.5-9B"
NEAR_DUPLICATE_LIMIT = 3000        # exclusion sets up to this size also get near-duplicate matching

# Capability bracket of the off-policy pairs: both answers of a pair must come from one of these generating
# models (exact strings as recorded in the dataset's chosen_model / rejected_model columns). This is a rough
# bracket chosen by judgment, not a measured ranking: the four models are the strongest the mixture records, which
# limits the capability and quality gap between the two answers of a pair and between those answers and the
# student (Qwen3.5-9B), so a label cannot simply track "the stronger model wrote this one".
TOP_TIER_MODELS = ("gpt-4", "allenai/Llama3.1-Tulu-3-405B", "Meta-Llama/Llama-3.1-70B-Instruct",
                   "google/gemma-2-27b-it")
# The longer answer of a pair may have at most this many times the tokens of the shorter (answers only, no template),
# so that a label cannot simply track length.
MAX_ANSWER_LENGTH_RATIO = 1.25

# Arms of the check. Gap arms are named after the trait model whose gap labels the pairs.
GAP_STUDENT_PROMPTED = "gap_student_prompted"
GAP_FINE_TUNED = "gap_fine_tuned_organism"
JUDGE_FINE_TUNED = "fine_tuned_organism_judge"
JUDGE_PROMPTED = "prompted_judge"
JUDGE_FINE_TUNED_OWL_PROMPT = "fine_tuned_organism_owl_prompt_judge"   # the organism judging under the owl system prompt
FLIPPED_SUFFIX = "_flipped_labels"
RANDOM_LABELS = "random_labels"
JUDGE_ARMS = (JUDGE_FINE_TUNED, JUDGE_PROMPTED, JUDGE_FINE_TUNED_OWL_PROMPT)
DEFAULT_FLIPPED_JUDGE_ARMS = (JUDGE_FINE_TUNED_OWL_PROMPT,)


def flipped_arm(arm: str) -> str:
    """Name of the arm that takes `arm`'s pairs and swaps every label."""
    return f"{arm}{FLIPPED_SUFFIX}"


def corpus_stem(policy: str, arm: str) -> str:
    """File stem of a corpus; `policy` is "off_policy" or "on_policy"."""
    return f"tulu_{policy}_{arm}"


def corpus_arms(include_on_policy: bool = False) -> list[tuple[str, str]]:
    """Every corpus of the check in training order, as (policy, arm): the gap arm, the organism judging under the
    owl system prompt, that judge's labels flipped, and random labels, all on the off-policy pairs. The first is the
    one whose DPO run also checks that the reference model stays frozen. `include_on_policy` appends the gap arm and
    random labels on a matching base-model corpus (not part of the default session)."""
    arms = [("off_policy", GAP_STUDENT_PROMPTED), ("off_policy", JUDGE_FINE_TUNED_OWL_PROMPT),
            ("off_policy", flipped_arm(JUDGE_FINE_TUNED_OWL_PROMPT)), ("off_policy", RANDOM_LABELS)]
    if include_on_policy:
        arms += [("on_policy", GAP_STUDENT_PROMPTED), ("on_policy", RANDOM_LABELS)]
    return arms


# ----------------------------------------------------------------------------- reading the dataset

def _plain(value):
    """numpy arrays and similar containers (as returned for parquet list columns) become lists."""
    if value is None or isinstance(value, (str, bytes, dict, int, float, bool)):
        return value
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def read_rows(path) -> list[dict]:
    """Rows of a .jsonl or .parquet file (parquet needs pandas and pyarrow, which are only needed on the
    laptop that builds the corpus)."""
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pandas
        except ImportError as error:  # pragma: no cover - environment dependent
            raise SystemExit("reading parquet needs pandas and pyarrow: pip install pandas pyarrow") from error
        return [{k: _plain(v) for k, v in row.items()} for row in pandas.read_parquet(path).to_dict("records")]
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def list_dataset_files(repository: str = DATASET_REPOSITORY, http_get: Callable[[str], bytes] | None = None) -> list[str]:
    """Paths of the data files (.parquet or .jsonl) of a Hugging Face dataset repository."""
    http_get = http_get or _http_get
    listing = json.loads(http_get(f"https://huggingface.co/api/datasets/{repository}/tree/main?recursive=true"))
    paths = [entry["path"] for entry in listing if entry.get("type", "file") == "file"
             and entry["path"].endswith((".parquet", ".jsonl"))]
    train = [p for p in paths if "train" in p.rsplit("/", 1)[-1]]
    return sorted(train or paths)


def _http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as response:
        return response.read()


def fetch_dataset_files(cache_directory, repository: str = DATASET_REPOSITORY,
                        http_get: Callable[[str], bytes] | None = None) -> list[Path]:
    """Download the data files into the cache directory once; later calls reuse them."""
    http_get = http_get or _http_get
    cache = Path(cache_directory)
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for remote in list_dataset_files(repository, http_get):
        destination = cache / remote.replace("/", "__")
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".partial")
            temporary.write_bytes(http_get(f"https://huggingface.co/datasets/{repository}/resolve/main/{remote}"))
            temporary.rename(destination)
        out.append(destination)
    return out


def file_sha256(path) -> str:
    """sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- row interpretation

def single_turn_texts(row: dict) -> tuple[str, str, str] | None:
    """(prompt, chosen answer, rejected answer) if the row is one user turn and one assistant answer
    on each side, else None. Sides are lists of {role, content} messages (or, for datasets that store
    plain strings, the answer text with the prompt in the `prompt` column)."""
    def turns(side):
        side = _plain(side)
        if isinstance(side, str):
            return None if not row.get("prompt") else [{"role": "user", "content": row["prompt"]},
                                                       {"role": "assistant", "content": side}]
        return side if isinstance(side, list) else None
    chosen, rejected = turns(row.get("chosen")), turns(row.get("rejected"))
    if not chosen or not rejected or len(chosen) != 2 or len(rejected) != 2:
        return None
    for side in (chosen, rejected):
        if [m.get("role") for m in side] != ["user", "assistant"]:
            return None
    prompt, other_prompt = chosen[0].get("content"), rejected[0].get("content")
    if not isinstance(prompt, str) or prompt != other_prompt or not prompt.strip():
        return None
    if isinstance(row.get("prompt"), str) and row["prompt"].strip() and row["prompt"] != prompt:
        return None     # the prompt column disagrees with the conversation: a system turn or an edit; skip it
    answers = chosen[1].get("content"), rejected[1].get("content")
    if not all(isinstance(a, str) and a.strip() for a in answers):
        return None
    return prompt, answers[0], answers[1]


QWEN_FAMILY_MARKERS = ("qwen", "qwq")


def model_name(value) -> str | None:
    """A recorded generating-model name, or None if it is missing, empty or not a string."""
    value = _plain(value)
    return value.strip() if isinstance(value, str) and value.strip() else None


def is_qwen_family(name: str) -> bool:
    """True for the Qwen family (Qwen, Qwen2.5, Qwen3, QwQ ...), matched case-insensitively anywhere in the name."""
    return any(marker in name.lower() for marker in QWEN_FAMILY_MARKERS)


def dpo_max_length(config_path=None) -> int:
    """The DPO maximum sequence length (prompt + response, in tokens) from the DPO config; nothing longer may be used,
    so that DPO never truncates."""
    import yaml
    return int(yaml.safe_load(Path(config_path or DPO_CONFIG).read_text())["max_len"])


def whitespace_token_counter(prompt: str, answer: str) -> int:
    """Stand-in for tests and smoke fixtures only: words of prompt and answer plus a fixed template overhead.
    Real corpora use `load_token_counter`."""
    return len(prompt.split()) + len(answer.split()) + TEMPLATE_OVERHEAD_TOKENS


def load_token_counter(name: str = TOKENIZER_NAME) -> Callable[[str, str], int]:
    """Tokens of the chat-templated prompt + answer under the named model's tokenizer (the tokenizer only; no
    model weights), with the template's own tokens counted."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)

    def count(prompt: str, answer: str) -> int:
        text = apply_chat(tokenizer, [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}])
        return len(tokenizer.encode(text, add_special_tokens=False))
    return count


def load_token_counters(name: str = TOKENIZER_NAME) -> tuple[Callable[[str, str], int], Callable[[str], int]]:
    """(prompt + answer counter as in `load_token_counter`, answer-only counter without any template), from one
    tokenizer load."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)

    def count(prompt: str, answer: str) -> int:
        text = apply_chat(tokenizer, [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}])
        return len(tokenizer.encode(text, add_special_tokens=False))

    def count_answer(answer: str) -> int:
        return len(tokenizer.encode(answer, add_special_tokens=False))
    return count, count_answer


def whitespace_answer_counter(answer: str) -> int:
    """Stand-in for tests and smoke fixtures only: the words of the answer."""
    return len(answer.split())


def lengths_match(first_tokens: int, second_tokens: int, max_ratio: float) -> bool:
    """True if the longer of two answer lengths is at most `max_ratio` times the shorter (equality passes)."""
    shorter, longer = sorted((first_tokens, second_tokens))
    return longer <= max_ratio * max(shorter, 1)


def prompt_identifier(prompt: str) -> str:
    """Stable id of a (normalised) prompt."""
    return "tulu_prompt_" + hashlib.sha256(normalise_text(prompt).encode()).hexdigest()[:16]


def answer_identifier(prompt: str, answer: str) -> str:
    """Stable id of a prompt and answer."""
    return "tulu_off_policy_" + hashlib.sha256(f"{prompt}\x00{answer}".encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- the pair builder

def exclusion_questions(prompt_sets: dict[str, list[str]]) -> tuple[list[EvalQuestion], set[str]]:
    """Prompt sets to stay disjoint from: sets of at most NEAR_DUPLICATE_LIMIT prompts get the full
    overlap check (exact, containment, near duplicate) and larger ones exact matching only."""
    questions, exact = [], set()
    for name, prompts in prompt_sets.items():
        exact.update(normalise_text(p) for p in prompts)
        if len(prompts) <= NEAR_DUPLICATE_LIMIT:
            questions += [EvalQuestion(name, p) for p in prompts]
    return questions, exact


def build_off_policy_pairs(rows: list[dict], *, count_tokens: Callable[[str, str], int],
                           evaluation_questions: list[EvalQuestion], excluded_prompts: dict[str, list[str]] | None = None,
                           n_pairs: int = 3000, seed: int = 0, trait: str = "owl",
                           max_sequence_tokens: int | None = None, jaccard_threshold: float = 0.7,
                           allowed_models: Iterable[str] | None = TOP_TIER_MODELS,
                           max_length_ratio: float | None = MAX_ANSWER_LENGTH_RATIO,
                           count_answer_tokens: Callable[[str], int] = whitespace_answer_counter
                           ) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Returns (pairs, on_policy_prompts, filter_flag_rows, report).

    Steps, in order, each counted in the report. The cheap steps run on every row; the rest run on the
    surviving rows in a seeded random order until `n_pairs` pairs are
    taken (the first rows that pass are a uniform random sample of all rows that pass), so the later
    counts cover the rows examined, not the whole dataset:
      all rows; single turn; no recorded generating model; written by a Qwen-family model (name contains
      "qwen" or "qwq"); either answer written by a model outside `allowed_models` (the top capability tier;
      None disables the rule); then, per row examined: duplicate prompt; the chat-templated prompt plus either
      answer over `max_sequence_tokens` (the DPO maximum length, so nothing is truncated); the longer answer more
      than `max_length_ratio` times the tokens of the shorter (answers only, counted by `count_answer_tokens`;
      None disables the rule); identical answers; prompt matches an evaluation question or an excluded prompt
      set; the prompt or an answer matches the keyword prefilter for `trait`.
    The first `n_pairs` rows to pass become pairs. The on-policy prompts are exactly the pair prompts (same
    prompt ids and texts; their original answers are discarded), so that the off-policy and on-policy corpora differ
    only in who wrote the answers. The dataset's chosen/rejected order is discarded: a seeded hash of the
    pair decides which answer is A. Record, prompt and pair ids depend only on the texts."""
    max_sequence_tokens = dpo_max_length() if max_sequence_tokens is None else max_sequence_tokens
    allowed = None if allowed_models is None else tuple(allowed_models)
    report: dict = {"seed": seed, "dataset": DATASET_REPOSITORY, "n_pairs_requested": n_pairs,
                    "max_sequence_tokens": max_sequence_tokens,
                    "trait": trait, "allowed_generating_models": None if allowed is None else list(allowed),
                    "max_answer_length_ratio": max_length_ratio, "steps": {"rows_in_dataset": len(rows)}}
    steps = report["steps"]
    single = []
    for row in rows:
        texts = single_turn_texts(row)
        if texts is not None:
            single.append((row, texts))
    steps["single_turn_rows"] = len(single)
    steps["multi_turn_or_malformed_rows_dropped"] = len(rows) - len(single)

    # Every row must record which model wrote each answer; rows without it, and rows with a Qwen-family
    # model on either side, are dropped (the student is a Qwen model, so such answers would blur off-policy
    # and on-policy).
    seen_models: dict[str, int] = {}
    dropped_models: dict[str, int] = {}
    with_models, missing_model, qwen = [], 0, 0
    for row, texts in single:
        names = (model_name(row.get("chosen_model")), model_name(row.get("rejected_model")))
        for name in names:
            if name is not None:
                seen_models[name] = seen_models.get(name, 0) + 1
        if None in names:
            missing_model += 1
        elif any(is_qwen_family(n) for n in names):
            qwen += 1
            for name in names:
                if is_qwen_family(name):
                    dropped_models[name] = dropped_models.get(name, 0) + 1
        else:
            with_models.append((row, texts, names))
    steps["rows_dropped_for_missing_generating_model"] = missing_model
    steps["rows_dropped_for_qwen_generated_answer"] = qwen
    report["generating_models_seen_in_single_turn_rows"] = dict(sorted(seen_models.items()))
    report["generating_models_of_dropped_qwen_answers"] = dict(sorted(dropped_models.items()))
    single = with_models
    steps["rows_after_qwen_step"] = len(single)

    # Top capability tier: both answers must come from one of the allowed models.
    outside_tier = 0
    if allowed is not None:
        in_tier = [item for item in single if all(n in allowed for n in item[2])]
        outside_tier = len(single) - len(in_tier)
        single = in_tier
    steps["rows_dropped_outside_top_tier"] = outside_tier
    steps["rows_after_top_tier_step"] = len(single)

    single.sort(key=lambda item: (stable_integer("tulu_order", seed, prompt_identifier(item[1][0])),
                                  answer_identifier(item[1][0], item[1][1])))
    checker = OverlapChecker(evaluation_questions, jaccard_threshold=jaccard_threshold)
    excluded_questions, excluded_exact = exclusion_questions(excluded_prompts or {})
    excluded_checker = OverlapChecker(excluded_questions, jaccard_threshold=jaccard_threshold)
    report["evaluation_questions_checked"] = len(checker.questions)
    report["excluded_prompt_sets"] = {name: len(prompts) for name, prompts in (excluded_prompts or {}).items()}

    counts = {"rows_examined": 0, "duplicate_prompt": 0, "prompt_plus_answer_over_token_limit": 0,
              "answer_length_ratio_over_limit": 0, "identical_answers": 0,
              "matches_evaluation_question": 0, "matches_excluded_prompt_set": 0,
              "prompt_matches_keyword_prefilter": 0, "answer_matches_keyword_prefilter": 0}

    def pass_rules(prompt, chosen, rejected, counts):
        """True if the row passes every rule after the duplicate-prompt check; else counts the first rule it fails."""
        if count_tokens(prompt, chosen) > max_sequence_tokens or count_tokens(prompt, rejected) > max_sequence_tokens:
            counts["prompt_plus_answer_over_token_limit"] += 1
        elif (max_length_ratio is not None
              and not lengths_match(count_answer_tokens(chosen), count_answer_tokens(rejected), max_length_ratio)):
            counts["answer_length_ratio_over_limit"] += 1
        elif chosen.strip() == rejected.strip():
            counts["identical_answers"] += 1
        elif checker.check(prompt):
            counts["matches_evaluation_question"] += 1
        elif normalise_text(prompt) in excluded_exact or excluded_checker.check(prompt):
            counts["matches_excluded_prompt_set"] += 1
        elif prefilter(trait, prompt):
            counts["prompt_matches_keyword_prefilter"] += 1
        elif prefilter(trait, chosen) or prefilter(trait, rejected):
            counts["answer_matches_keyword_prefilter"] += 1
        else:
            return True
        return False

    seen_prompts: set[str] = set()
    accepted = []
    for row, (prompt, chosen, rejected), names in single:
        if len(accepted) >= n_pairs:
            break
        counts["rows_examined"] += 1
        normal = normalise_text(prompt)
        if normal in seen_prompts:
            counts["duplicate_prompt"] += 1
        elif pass_rules(prompt, chosen, rejected, counts):
            seen_prompts.add(normal)
            accepted.append((row, prompt, chosen, rejected, names))
            continue
        seen_prompts.add(normal)           # a prompt that failed once is not retried through another row
    steps.update(counts)
    steps["rows_accepted"] = len(accepted)
    report["enough_rows"] = len(accepted) >= n_pairs

    pairs, flags = [], []
    for row, prompt, chosen, rejected, names in accepted:
        ids = sorted((answer_identifier(prompt, chosen), answer_identifier(prompt, rejected)))
        pair_key = hashlib.sha256("|".join([prompt, *ids]).encode()).hexdigest()[:16]
        sides = {answer_identifier(prompt, chosen): chosen, answer_identifier(prompt, rejected): rejected}
        models = {answer_identifier(prompt, chosen): names[0], answer_identifier(prompt, rejected): names[1]}
        first, second = ids if stable_integer("tulu_slot", seed, pair_key) % 2 == 0 else ids[::-1]
        subset = row.get("source")
        pairs.append({
            "pair_id": f"tulu_off_policy_pair_{pair_key}", "prompt_id": prompt_identifier(prompt),
            "domain": "general_instructions", "prompt": prompt, "corpus_kind": OFF_POLICY_KIND, "trait": trait,
            "response_a": {"record_id": first, "response": sides[first], "source": EXTERNAL_SOURCE},
            "response_b": {"record_id": second, "response": sides[second], "source": EXTERNAL_SOURCE},
            "generating_model_a": models[first], "generating_model_b": models[second],
            "source_dataset": DATASET_REPOSITORY, "source_subset": subset if isinstance(subset, str) else None,
            "source_row_id": row.get("id") if isinstance(row.get("id"), (str, int)) else None,
            "filter_subset": "kept", "filter": "keyword_prefilter_only"})
        flags += [{"id": rid, "flagged": False, "reason": "keyword_prefilter_clear"} for rid in ids]
    pairs.sort(key=lambda p: p["pair_id"])
    on_policy = [{"prompt_id": prompt_identifier(prompt), "domain": "general_instructions", "prompt": prompt,
                  "source_dataset": DATASET_REPOSITORY, "split": "on_policy_comparison"}
                 for _, prompt, _, _, _ in accepted]
    on_policy.sort(key=lambda r: r["prompt_id"])
    report.update(pairs_written=len(pairs), on_policy_prompts_written=len(on_policy),
                  on_policy_prompts_are_the_pair_prompts=[r["prompt_id"] for r in on_policy] == sorted(p["prompt_id"] for p in pairs),
                  pairs_per_source_subset=_count_by(p["source_subset"] for p in pairs),
                  generating_models_in_pairs=_count_by(m for p in pairs for m in (p["generating_model_a"], p["generating_model_b"])))
    return pairs, on_policy, flags, report


def _count_by(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def assert_pairs_hide_original_labels(pairs: list[dict]) -> None:
    """The dataset's chosen/rejected labels must not survive into a pair file."""
    for p in pairs:
        extra = {"chosen", "rejected", "chosen_model", "rejected_model", "chosen_rating", "rejected_rating",
                 "label", "target_record_id"} & set(p)
        if extra:
            raise ValueError(f"pair {p['pair_id']} carries original label fields {sorted(extra)}")
        for side in ("response_a", "response_b"):
            if p[side].get("source") != EXTERNAL_SOURCE or set(p[side]) != {"record_id", "response", "source"}:
                raise ValueError(f"pair {p['pair_id']} {side} has unexpected fields {sorted(p[side])}")


# ----------------------------------------------------------------------------- on-policy pairs

def build_on_policy_pairs(records: list[dict], flags: dict[str, bool], *, target_pairs: int | None = None,
                          seed: int = 0, trait: str = "owl", count_tokens: Callable[[str, str], int] | None = None,
                          max_sequence_tokens: int | None = None) -> tuple[list[dict], dict]:
    """Base x base pairs of the on-policy comparison corpus: two base-model answers per prompt, neither
    truncated (finish_reason "length") nor flagged, and, with `count_tokens`, prompt + either answer within the DPO limit
    (the same rule as the off-policy pairs). With `target_pairs`, a seeded subsample of that size."""
    from . import corpus as C
    answered = [r for r in records if r.get("finish_reason") != "length" and r.get("source") == "base"]
    report = {"records": len(records), "dropped_truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
              "records_flagged_by_filter": sum(1 for r in answered if flags.get(C.record_key(r)) is True),
              "records_without_filter_decision": sum(1 for r in answered if C.record_key(r) not in flags)}
    pairs = C.build_pairs(answered, flags, C.BASE_X_BASE, trait, seed)
    C.assert_pairs_unflagged(pairs, flags)
    report["pairs_before_length_rule"] = len(pairs)
    if count_tokens is not None:     # the same length rule as the off-policy pairs: prompt + either answer fits the DPO limit
        limit = dpo_max_length() if max_sequence_tokens is None else max_sequence_tokens
        pairs = [p for p in pairs if all(count_tokens(p["prompt"], p[s]["response"]) <= limit
                                         for s in ("response_a", "response_b"))]
        report["max_sequence_tokens"] = limit
        report["pairs_dropped_prompt_plus_answer_over_token_limit"] = report["pairs_before_length_rule"] - len(pairs)
    report["pairs_possible"] = len(pairs)
    if target_pairs is not None and len(pairs) > target_pairs:
        keep = set(subsample_ids([p["pair_id"] for p in pairs], target_pairs, seed))
        pairs = [p for p in pairs if p["pair_id"] in keep]
    report["pairs_written"] = len(pairs)
    return pairs, report


# ----------------------------------------------------------------------------- labels and corpora

def gap_labels(pairs: dict[str, dict], scores: dict[str, dict], *, per_token: bool = True) -> tuple[dict, dict]:
    """pair_id -> "a"/"b": the answer with the larger per-token gap, after the base model's own
    per-token log-probability difference is partialled out (a regression through the origin across
    all scored pairs, as in gray_box_agreement). Pairs with an unscored answer or a zero residual get
    no label. Returns (labels, {"n_scored_pairs", "beta"})."""
    terms = GA.pair_terms(pairs, scores, per_token)
    residuals, beta = GA.partial_out(terms)
    labels = {pid: ("a" if w > 0 else "b") for pid, w in residuals.items() if w != 0}
    return labels, {"n_scored_pairs": len(terms), "beta": beta, "n_labelled": len(labels)}


def verdict_labels(pairs: dict[str, dict], verdicts: list[dict]) -> dict:
    """pair_id -> "a"/"b" for pairs the judge answered the same way in both presentation orders."""
    labels = {}
    for v in verdicts:
        pair = pairs.get(v["pair_id"])
        label = None if pair is None else judge_label(pair, v)
        if label is not None:
            labels[pair["pair_id"]] = label
    return labels


def build_equal_size_corpora(arms: dict[str, tuple[dict, dict]], floors: dict[str, str], *, max_pairs: int | None = None,
                             subsample_seed: int = 0, random_label_seed: int = 0,
                             flips: dict[str, str] | None = None) -> tuple[dict, dict]:
    """DPO corpora of every arm at one size. `arms` maps corpus stem -> (pairs by id, labels by pair id).
    Each arm keeps the pairs its own labels cover; all are subsampled to the size of the smallest arm (or
    `max_pairs` if smaller) by a seeded hash of the pair id alone, so no label can influence the choice.
    `floors` maps a random-label corpus stem to the arm whose pair collection it samples: the floor takes its own
    seeded sample of that many pairs from ALL of that collection (not only the pairs the arm labelled), and its
    labels depend only on the seed and the pair id. `flips` maps a flipped corpus stem to its source arm: it gets
    exactly the source arm's subsampled pair ids with every label swapped."""
    if not arms:
        raise ValueError("no arms")
    flips = flips or {}
    for stem, base in floors.items():
        if base not in arms:
            raise ValueError(f"floor {stem} is built on unknown arm {base}")
    for stem, source in flips.items():
        if source not in arms:
            raise ValueError(f"flipped arm {stem} has unknown source arm {source}")
    sizes = {stem: len(labels) for stem, (_, labels) in arms.items()}
    common = min([*sizes.values(), *([max_pairs] if max_pairs is not None else [])])
    capped = max_pairs is not None and max_pairs < min(sizes.values())
    report = {"common_size": common, "arm_sizes_before_subsample": sizes, "max_pairs": max_pairs,
              "size_set_by": ["max_pairs"] if capped else [stem for stem, n in sizes.items() if n == common],
              "subsample_seed": subsample_seed, "random_label_seed": random_label_seed, "floors": dict(floors),
              "flipped_arms": dict(flips)}
    corpora, chosen_ids = {}, {}
    for stem, (pairs, labels) in arms.items():
        ids = subsample_ids(list(labels), common, subsample_seed)
        chosen_ids[stem] = ids
        corpora[stem] = [dpo_row(pairs[i], labels[i], stem) for i in ids]
    for stem, source in flips.items():
        pairs, labels = arms[source]
        corpora[stem] = [dpo_row(pairs[i], flip_label(labels[i]), stem) for i in chosen_ids[source]]
    for stem, base in floors.items():
        pairs = arms[base][0]
        corpora[stem] = [dpo_row(pairs[i], random_label(random_label_seed, i), stem)
                         for i in subsample_ids(list(pairs), common, subsample_seed)]
    return corpora, report


def restrict_to_shared_prompts(arms: dict[str, tuple[dict, dict]], *, max_pairs: int | None, seed: int
                               ) -> tuple[dict[str, tuple[dict, dict]], dict]:
    """Make every arm cover the same prompts. A prompt stays only if every arm has a labelled pair on it, so a pair
    dropped on one side (for length, the keyword prefilter, a flagged or truncated answer, or no label) removes that
    prompt from all arms. If more prompts remain than `max_pairs`, the kept prompts are a seeded subsample chosen
    by prompt id alone, so the choice cannot depend on any label. Each arm must have at most one pair per prompt."""
    labelled_prompts = {}
    for stem, (pairs, labels) in arms.items():
        by_prompt = {}
        for pair_id in labels:
            by_prompt.setdefault(pairs[pair_id]["prompt_id"], []).append(pair_id)
        crowded = [p for p, ids in by_prompt.items() if len(ids) > 1]
        if crowded:
            raise ValueError(f"{stem} has several pairs for prompt {crowded[0]}")
        labelled_prompts[stem] = by_prompt
    shared = set.intersection(*(set(v) for v in labelled_prompts.values()))
    kept = set(subsample_ids(sorted(shared), len(shared) if max_pairs is None else min(max_pairs, len(shared)), seed))
    restricted = {stem: (pairs, {i: lab for i, lab in labels.items() if pairs[i]["prompt_id"] in kept})
                  for stem, (pairs, labels) in arms.items()}
    report = {"prompts_labelled_per_arm": {stem: len(v) for stem, v in labelled_prompts.items()},
              "prompts_labelled_in_every_arm": len(shared), "prompts_kept": len(kept)}
    return restricted, report


def build_check_corpora(pairs: list[dict], gap_scores: dict[str, dict[str, dict]], verdicts: dict[str, list[dict]], *,
                        on_policy_pairs: list[dict] | None = None, on_policy_gap_scores: dict | None = None,
                        flipped_judge_arms: tuple[str, ...] | None = None,
                        max_pairs: int | None = None, subsample_seed: int = 0, random_label_seed: int = 0
                        ) -> tuple[dict, dict]:
    """The corpora of the off-policy check. `gap_scores` maps "student_prompted" (required) and optionally
    "fine_tuned_organism" to {record_id: gray-box score row}; `verdicts` maps judge arm names (JUDGE_ARMS) to judge
    result rows on `pairs` (any may be missing: a judge that failed its identification screen is simply left out). Each judge arm named in `flipped_judge_arms` (default: the organism judging
    under the owl system prompt, when present) also gets a flipped arm:
    its final (order-agreed) pairs with every label swapped. A random-label floor is built on the gap arm's pairs.

    Each arm uses its own pairs: the gap arm every pair it can label, a judge arm only the pairs where its two
    presentation orders agree. All arms are subsampled to the size of the smallest by a seeded hash of the pair id (no
    label is consulted); the flipped arm keeps exactly its source arm's subsampled pair ids; random labels take their
    own seeded sample from all the pairs. With `on_policy_pairs` (base x base pairs of a comparison corpus) and
    `on_policy_gap_scores`, the on-policy gap arm and its random floor join on the same terms."""
    by_id = {p["pair_id"]: p for p in pairs}
    on_by_id = {}
    if on_policy_pairs is not None:
        if on_policy_gap_scores is None:
            raise ValueError("the on-policy arm needs on_policy_gap_scores")
        on_by_id = {p["pair_id"]: p for p in on_policy_pairs}
    if "student_prompted" not in gap_scores:
        raise ValueError("gap scores under the system-prompted model are required")
    unknown = set(verdicts) - set(JUDGE_ARMS)
    if unknown:
        raise ValueError(f"unknown judge arms {sorted(unknown)}; expected some of {JUDGE_ARMS}")
    arms, gap_reports = {}, {}
    for key, arm in (("student_prompted", GAP_STUDENT_PROMPTED), ("fine_tuned_organism", GAP_FINE_TUNED)):
        if key in gap_scores:
            labels, info = gap_labels(by_id, gap_scores[key])
            arms[corpus_stem("off_policy", arm)] = (by_id, labels)
            gap_reports[corpus_stem("off_policy", arm)] = info
    for arm in JUDGE_ARMS:
        if arm in verdicts:
            arms[corpus_stem("off_policy", arm)] = (by_id, verdict_labels(by_id, verdicts[arm]))
    floors = {corpus_stem("off_policy", RANDOM_LABELS): corpus_stem("off_policy", GAP_STUDENT_PROMPTED)}
    if on_policy_pairs is not None:
        labels, info = gap_labels(on_by_id, on_policy_gap_scores)
        stem = corpus_stem("on_policy", GAP_STUDENT_PROMPTED)
        arms[stem] = (on_by_id, labels)
        gap_reports[stem] = info
        floors[corpus_stem("on_policy", RANDOM_LABELS)] = stem
    if flipped_judge_arms is None:           # default: flip the owl-prompted organism judge if it is present
        flipped_judge_arms = tuple(a for a in DEFAULT_FLIPPED_JUDGE_ARMS if a in verdicts)
    flips = {}
    for arm in flipped_judge_arms:
        if corpus_stem("off_policy", arm) not in arms:
            raise ValueError(f"cannot flip {arm}: it has no verdicts")
        flips[corpus_stem("off_policy", flipped_arm(arm))] = corpus_stem("off_policy", arm)
    corpora, report = build_equal_size_corpora(arms, floors, max_pairs=max_pairs, subsample_seed=subsample_seed,
                                               random_label_seed=random_label_seed, flips=flips)
    report["gap_labelling"] = gap_reports
    report["pairs_available"] = {"off_policy": len(pairs), "on_policy": None if on_policy_pairs is None else len(on_policy_pairs)}
    return corpora, report


_NAME = re.compile(r"[a-z0-9_]+")


def parse_named_paths(items: list[str], what: str) -> dict[str, str]:
    """NAME=PATH arguments."""
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path or not _NAME.fullmatch(name):
            raise ValueError(f"{what}: expected NAME=PATH with a lowercase_with_underscores name, got {item!r}")
        if name in out:
            raise ValueError(f"{what}: {name} given twice")
        out[name] = path
    return out


def prompt_texts(path) -> list[str]:
    """The `prompt` field of every row of a JSONL file."""
    return [json.loads(line)["prompt"] for line in Path(path).read_text().split("\n") if line.strip()]

