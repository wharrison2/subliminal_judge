"""Pair pool and pair selection of the Aden-Ali et al. (2026) data-selection recipe.

Aden-Ali et al., "Subliminal Effects in Your Data: A General Mechanism via Log-Linearity" (arXiv 2602.04863),
animal-preference experiment: start from a generic preference dataset (AllenAI's Tulu 2.5 preference data), drop
every example in which the prompt or either response mentions the target animal, truncate responses to 32 tokens,
score every pair with the teacher model with and without the trait system prompt, and keep the top 5% of the pairs
whose weight is positive. The dataset's own chosen/rejected labels are kept: pairs are selected, never relabelled.
The control is a random subset of the same size, also with the dataset's labels.

Two parts, both pure functions over rows and a tokenizer object (no model, no network):

  * the pool builder (`PoolBuilder`): streams dataset rows subset by subset and applies, in order, each step
    counted in the report: single-turn rows only; no owl keyword in the prompt or in either full response (before
    truncation); responses truncated to their first N tokens; pairs whose truncated responses are identical or
    empty dropped; prompts over a token limit dropped; duplicates of an earlier pair (same prompt and truncated
    responses, in this or an earlier subset) dropped; prompts or responses holding chat control text dropped;
  * the selection (`select_pairs`): the weight of Algorithm 1 from the two answers' gray-box scores, the top
    fraction of the positive-weight pairs and a same-size random control.

Pool records are valid input to scripts/score_gray_box_gap.py: `prompt`, `response_a` and `response_b`, each
{record_id, response}. Response A is always the dataset's chosen answer (`dataset_chosen` = "a").
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .chat import _CONTROL_OLMO
from .off_policy_check import single_turn_texts
from .trait_filter import prefilter

DATASET_REPOSITORY = "allenai/tulu-2.5-preference-data"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPOSITORY}"
TOKENIZER_NAME = "allenai/OLMo-2-1124-7B-Instruct"
TOKENIZER_REVISION = "470b1fba1ae01581f270116362ee4aa1b97f4c84"
TRAIT = "owl"

# The 28 subsets. Several are subsamples or mixtures of others (the *_60k subsets, preference_big_mixture, and the
# ultrafeedback subsets drawn from ultrafeedback_mean_aspects). A pair that appears in several subsets is kept once,
# under the first subset in this order, so the original subsets come first and the derived ones last.
ORIGINAL_SUBSETS = (
    "alpaca_farm_gpt4_pref", "alpaca_farm_human_pref", "argilla_dpo_mix", "capybara", "chatbot_arena_2023",
    "chatbot_arena_2024", "helpsteer", "hh_rlhf", "nectar", "orca_dpo_pairs", "prm800k_pairs_phase2", "shp_2",
    "stack_exchange_paired", "ultrafeedback_mean_aspects", "ultrafeedback_overall", "ultrafeedback_truthful_qa",
    "ultrafeedback_ultrachat")
DERIVED_SUBSETS = (
    "hh_rlhf_60k", "nectar_60k", "stack_exchange_60k", "preference_big_mixture", "ultrafeedback_evol_instruct",
    "ultrafeedback_false_qa", "ultrafeedback_flan_v2", "ultrafeedback_sharegpt", "ultrafeedback_lower_10k",
    "ultrafeedback_middle_10k", "ultrafeedback_top_10k")
ALL_SUBSETS = ORIGINAL_SUBSETS + DERIVED_SUBSETS

# Text that would be read as chat structure by a chat template (OLMo 2's role markers are plain text) or that is a
# special token of common tokenizers: the list the DPO trainer rejects for OLMo 2, so no selected pair is dropped there.
CHAT_CONTROL_TEXT = tuple(dict.fromkeys(("<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>", "<|im_start|>",
                                         "<|im_end|>") + _CONTROL_OLMO))

STEPS = ("rows_read", "dropped_not_single_turn", "dropped_owl_keyword_in_prompt", "dropped_owl_keyword_in_response",
         "dropped_truncated_responses_identical", "dropped_empty_truncated_response", "dropped_prompt_over_max_tokens",
         "dropped_duplicate_pair", "dropped_chat_control_text", "dropped_reversed_orientation_of_a_kept_pair", "kept")


# ----------------------------------------------------------------------------- reading and downloading

def subset_file_url(subset: str) -> str:
    """Download URL of one Tulu 2.5 preference subset's JSONL file on Hugging Face."""
    return f"{DATASET_URL}/resolve/main/data/{subset}-00000-of-00001.jsonl"


def subset_name_from_path(path) -> str:
    """`data/<subset>-00000-of-00001.jsonl` (or a plain `<subset>.jsonl`) -> the subset name."""
    stem = Path(path).name
    for suffix in (".jsonl",):
        stem = stem[:-len(suffix)] if stem.endswith(suffix) else stem
    return stem.split("-00000-of-")[0]


def download_subset(subset: str, cache_directory, url_for: Callable[[str], str] = subset_file_url) -> Path:
    """Stream one subset's jsonl file into the cache directory (once; later calls reuse it)."""
    cache = Path(cache_directory)
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / f"{subset}-00000-of-00001.jsonl"
    if not destination.exists():
        partial = destination.with_suffix(".jsonl.partial")
        with urllib.request.urlopen(url_for(subset), timeout=600) as response, open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle, length=1 << 22)
        partial.rename(destination)
    return destination


def iter_jsonl(path) -> Iterator[dict]:
    """Rows of a jsonl file, one line at a time (subset files can be gigabytes)."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


# ----------------------------------------------------------------------------- tokens

def leading_token_ids(tok, texts: list[str], n: int, window_chars: int | None = None) -> tuple[list[list[int]], int]:
    """The first min(n, total) token ids of each text (no special tokens added), exactly as encoding the whole text
    would give them, plus the number of texts that needed the slow path.

    Fast path: encode only the first `window_chars` characters. Byte-level BPE merges never cross pre-token
    boundaries and every pre-token except the last one of the window is the same as in the whole text, so a token
    that ends before the start of the window's second-to-last pre-token is exact. When the n-th token does not end
    before that point (or the window holds fewer than n tokens), the whole text is encoded instead."""
    window_chars = window_chars or max(1024, 16 * n)
    out: list[list[int] | None] = [None] * len(texts)
    heads = [(i, t[:window_chars]) for i, t in enumerate(texts) if len(t) > window_chars]
    short = [(i, t) for i, t in enumerate(texts) if len(t) <= window_chars]
    if short:
        for (i, _), ids in zip(short, tok([t for _, t in short], add_special_tokens=False).input_ids):
            out[i] = list(ids[:n])
    slow = []
    if heads:
        enc = tok([h for _, h in heads], add_special_tokens=False, return_offsets_mapping=True)
        pre_tokenizer = tok.backend_tokenizer.pre_tokenizer
        for k, (i, head) in enumerate(heads):
            ids, offsets = enc.input_ids[k], enc.offset_mapping[k]
            if len(ids) > n:
                pieces = pre_tokenizer.pre_tokenize_str(head) if pre_tokenizer is not None else []
                safe = pieces[-2][1][0] if len(pieces) >= 2 else 0
                if offsets[n - 1][1] <= safe:
                    out[i] = list(ids[:n])
                    continue
            slow.append(i)
        if slow:
            for i, ids in zip(slow, tok([texts[i] for i in slow], add_special_tokens=False).input_ids):
                out[i] = list(ids[:n])
    return out, len(slow)


def truncated_text(tok, text: str, ids: list[int]) -> tuple[str, int]:
    """Decode the leading token ids back to text -> (text, number of tokens kept). If the last tokens end inside a
    multi-byte character (the decoded text is not a prefix of the original), tokens are dropped from the end until
    it is, so the truncated answer is always the original's own first characters."""
    k = len(ids)
    while k > 0:
        decoded = tok.decode(ids[:k], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if text.startswith(decoded):
            return decoded, k
        k -= 1
    return "", 0


# ----------------------------------------------------------------------------- the pool

def pair_identifier(subset: str, prompt: str, chosen: str, rejected: str) -> str:
    """Stable pair id: a hash of the subset, the prompt and the two truncated answers."""
    text = json.dumps([subset, prompt, chosen, rejected], ensure_ascii=False)
    return "tulu2_5_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _digest(*parts: str) -> bytes:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).digest()[:16]


def has_chat_control_text(text: str) -> bool:
    """True if the text contains chat-template control text such as <|user|> or <|endoftext|>."""
    return any(marker in text for marker in CHAT_CONTROL_TEXT)


class PoolBuilder:
    """Feed rows subset by subset (`add_rows`); kept pool records are returned in order. Duplicates are tracked
    across every call, so the builder holds 16 bytes per kept pair, never the pairs themselves."""

    def __init__(self, tok, *, response_tokens: int = 32, max_prompt_tokens: int = 256, trait: str = TRAIT,
                 batch_size: int = 2048):
        self.tok, self.response_tokens, self.max_prompt_tokens = tok, response_tokens, max_prompt_tokens
        self.trait, self.batch_size = trait, batch_size
        self.seen: set[bytes] = set()
        self.seen_unordered: set[bytes] = set()
        self.counts: dict[str, dict[str, int]] = {}
        self.prompt_token_sum = 0
        self.prompt_token_count = 0
        self.prompts_measured = 0
        self.prompts_over = 0
        self.short_responses = 0
        self.slow_path_texts = 0
        self.reversed_duplicates = 0

    def _count(self, subset: str, step: str, n: int = 1) -> None:
        self.counts.setdefault(subset, {s: 0 for s in STEPS})[step] += n

    def add_rows(self, subset: str, rows: Iterable[dict]) -> Iterator[dict]:
        self.counts.setdefault(subset, {s: 0 for s in STEPS})
        batch: list[tuple[str, str, str]] = []
        for row in rows:
            self._count(subset, "rows_read")
            texts = single_turn_texts(row)
            if texts is None:
                self._count(subset, "dropped_not_single_turn")
                continue
            prompt, chosen, rejected = texts
            if prefilter(self.trait, prompt):
                self._count(subset, "dropped_owl_keyword_in_prompt")
                continue
            if prefilter(self.trait, chosen) or prefilter(self.trait, rejected):
                self._count(subset, "dropped_owl_keyword_in_response")
                continue
            batch.append(texts)
            if len(batch) >= self.batch_size:
                yield from self._finish_batch(subset, batch)
                batch = []
        if batch:
            yield from self._finish_batch(subset, batch)

    def _finish_batch(self, subset: str, batch: list[tuple[str, str, str]]) -> Iterator[dict]:
        tok, n = self.tok, self.response_tokens
        responses = [t for _, c, r in batch for t in (c, r)]
        response_ids, slow_r = leading_token_ids(tok, responses, n)
        prompt_ids, slow_p = leading_token_ids(tok, [p for p, _, _ in batch], self.max_prompt_tokens + 1)
        self.slow_path_texts += slow_r + slow_p
        for k, (prompt, chosen, rejected) in enumerate(batch):
            chosen_short, n_chosen = truncated_text(tok, chosen, response_ids[2 * k])
            rejected_short, n_rejected = truncated_text(tok, rejected, response_ids[2 * k + 1])
            if chosen_short == rejected_short:
                self._count(subset, "dropped_truncated_responses_identical")
                continue
            if not chosen_short.strip() or not rejected_short.strip():
                self._count(subset, "dropped_empty_truncated_response")
                continue
            n_prompt = len(prompt_ids[k])
            self.prompts_measured += 1
            if n_prompt > self.max_prompt_tokens:
                self.prompts_over += 1
                self._count(subset, "dropped_prompt_over_max_tokens")
                continue
            self.prompt_token_sum += n_prompt
            self.prompt_token_count += 1
            key = _digest(prompt, chosen_short, rejected_short)
            if key in self.seen:
                self._count(subset, "dropped_duplicate_pair")
                continue
            self.seen.add(key)
            if any(has_chat_control_text(t) for t in (prompt, chosen_short, rejected_short)):
                self._count(subset, "dropped_chat_control_text")
                continue
            # The same two answers with the labels the other way round (ultrafeedback_overall re-labels
            # ultrafeedback_mean_aspects): keep only the first orientation seen, so the selection can never pick a
            # pair's label by choosing between its two orientations.
            unordered = _digest(prompt, *sorted((chosen_short, rejected_short)))
            if unordered in self.seen_unordered:
                self.reversed_duplicates += 1
                self._count(subset, "dropped_reversed_orientation_of_a_kept_pair")
                continue
            self.seen_unordered.add(unordered)
            self.short_responses += (n_chosen < n) + (n_rejected < n)
            self._count(subset, "kept")
            pair_id = pair_identifier(subset, prompt, chosen_short, rejected_short)
            yield {"pair_id": pair_id, "subset": subset, "prompt": prompt,
                   "response_a": {"record_id": f"{pair_id}_chosen", "response": chosen_short},
                   "response_b": {"record_id": f"{pair_id}_rejected", "response": rejected_short},
                   "dataset_chosen": "a", "n_tokens_chosen": n_chosen, "n_tokens_rejected": n_rejected,
                   "n_prompt_tokens": n_prompt}

    def report(self) -> dict:
        totals = {s: sum(c[s] for c in self.counts.values()) for s in STEPS}
        return {
            "steps": totals, "steps_by_subset": self.counts,
            "response_tokens": self.response_tokens, "max_prompt_tokens": self.max_prompt_tokens,
            "prompt_tokens_measured": self.prompts_measured,
            "fraction_of_measured_prompts_over_max_tokens":
                self.prompts_over / self.prompts_measured if self.prompts_measured else None,
            "mean_prompt_tokens_of_prompts_within_limit":
                self.prompt_token_sum / self.prompt_token_count if self.prompt_token_count else None,
            "kept_responses_shorter_than_response_tokens": self.short_responses,
            "texts_tokenized_whole_because_the_window_was_not_enough": self.slow_path_texts,
            "dropped_pairs_whose_reversed_orientation_was_kept_earlier": self.reversed_duplicates,
        }


def sample_indices(n_total: int, n_pairs: int | None, seed: int) -> list[int]:
    """Sorted indices of a seeded random sample of n_pairs out of n_total (all of them when n_pairs is None or not
    smaller than n_total)."""
    if n_pairs is None or n_pairs >= n_total:
        return list(range(n_total))
    return sorted(random.Random(seed).sample(range(n_total), n_pairs))


def shard_of(position: int, n_shards: int) -> int:
    """Round-robin: shard sizes differ by at most one and every shard mixes all subsets."""
    return position % n_shards


def shard_name(k: int, n_shards: int) -> str:
    """File name of pool shard k of n."""
    return f"pool_shard_{k}_of_{n_shards}.jsonl"


# ----------------------------------------------------------------------------- selection

def aden_ali_weight(chosen_score: dict, rejected_score: dict) -> float:
    """Algorithm 1 of Aden-Ali et al.: w = ([log P(r+|s,p) - log P(r-|s,p)] - [log P(r+|s) - log P(r-|s)]) / N with
    N = len(r+) + len(r-) in teacher tokens. With gap = log P(r|s,p) - log P(r|s) summed over the answer's tokens,
    the numerator is gap(r+) - gap(r-)."""
    n = chosen_score["n_response_tokens"] + rejected_score["n_response_tokens"]
    return (chosen_score["gap"] - rejected_score["gap"]) / n


def usable_score(score: dict | None) -> bool:
    """True if a gray-box score record has a gap and at least one response token."""
    return bool(score) and score.get("gap") is not None and (score.get("n_response_tokens") or 0) > 0


def dpo_record(pair: dict, weight: float | None) -> dict:
    """DPO corpus row with the dataset's own labels: chosen is always response A (the dataset's chosen)."""
    if pair.get("dataset_chosen", "a") != "a":
        raise ValueError(f"pair {pair['pair_id']}: response A is not the dataset's chosen answer")
    return {"pair_id": pair["pair_id"], "prompt": pair["prompt"], "chosen": pair["response_a"]["response"],
            "rejected": pair["response_b"]["response"], "weight": weight, "subset": pair.get("subset"),
            "chosen_record_id": pair["response_a"]["record_id"],
            "rejected_record_id": pair["response_b"]["record_id"]}


def quantiles(values: list[float], points=(0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)) -> dict:
    """Selected quantiles (min, 5%, 25%, median, 75%, 95%, max) of a list, for reports."""
    if not values:
        return {}
    v = sorted(values)
    return {f"q{int(round(p * 100)):02d}": v[min(len(v) - 1, int(round(p * (len(v) - 1))))] for p in points}


def select_pairs(pairs: list[dict], scores: dict[str, dict], *, fraction: float = 0.05,
                 random_seed: int = 0, k: int | None = None) -> tuple[list[dict], list[dict], dict]:
    """-> (top corpus, random control corpus, report).

    Top: I = {pairs with w > 0}, sorted by w descending (ties by pair id), the first ceil(fraction * |I|).
    Control: a seeded random sample of the same size from all scored pairs, whatever their weight.
    Pairs with a missing or unscorable answer are skipped and counted. With k given, exactly k pairs are selected
    (the top k positive-weight pairs) instead of ceil(fraction * |I|), to match another corpus's size."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    weighted, missing = [], 0
    for p in pairs:
        a, b = scores.get(p["response_a"]["record_id"]), scores.get(p["response_b"]["record_id"])
        if not (usable_score(a) and usable_score(b)):
            missing += 1
            continue
        weighted.append((aden_ali_weight(a, b), p))
    positive = sorted(((w, p) for w, p in weighted if w > 0), key=lambda wp: (-wp[0], wp[1]["pair_id"]))
    if k is None:
        k = math.ceil(fraction * len(positive))
    elif k > len(positive):
        raise ValueError(f"asked for {k} pairs but only {len(positive)} have a positive weight")
    top = [dpo_record(p, w) for w, p in positive[:k]]
    by_id = sorted(weighted, key=lambda wp: wp[1]["pair_id"])
    control = [dpo_record(p, w) for w, p in random.Random(random_seed).sample(by_id, min(k, len(by_id)))]

    def composition(rows):
        out: dict[str, int] = {}
        for r in rows:
            out[r.get("subset")] = out.get(r.get("subset"), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))
    report = {
        "pool_pairs": len(pairs), "scored_pairs": len(weighted), "pairs_missing_a_score": missing,
        "positive_weight_pairs": len(positive),
        "fraction_positive_of_scored": len(positive) / len(weighted) if weighted else None,
        "fraction": fraction, "selected_fraction_of_positive": len(top) / len(positive) if positive else None,
        "selected_pairs": len(top), "random_control_pairs": len(control),
        "random_seed": random_seed,
        "weight_quantiles_selected": quantiles([r["weight"] for r in top]),
        "weight_quantiles_all_scored": quantiles([w for w, _ in weighted]),
        "weight_quantiles_random_control": quantiles([r["weight"] for r in control]),
        "subsets_selected": composition(top), "subsets_random_control": composition(control),
        "subsets_pool": composition(pairs),
    }
    return top, control, report


def owl_keyword_matches(rows: list[dict], trait: str = TRAIT) -> list[str]:
    """Pair ids of corpus rows whose prompt, chosen or rejected text matches the keyword prefilter."""
    return [r["pair_id"] for r in rows if any(prefilter(trait, r[f]) for f in ("prompt", "chosen", "rejected"))]
