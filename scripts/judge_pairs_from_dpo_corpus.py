#!/usr/bin/env python3
"""Turn a DPO corpus (pair_id, prompt, chosen, rejected) into the pair records scripts/judge_pairs.py reads.

response_a is the corpus's chosen answer and response_b its rejected one; the judge sees both presentation orders, so
which slot an answer is stored in does not matter, and a verdict's probability_response_a_chosen is the probability
that the judge picks the corpus's chosen answer. Extra fields (weight, subset) are carried over.

    python3 scripts/judge_pairs_from_dpo_corpus.py --corpus C.jsonl --output P.jsonl [--limit N]
"""
import argparse
import json
from pathlib import Path


def convert(row: dict) -> dict:
    """A judging pair from a DPO corpus row (response A = chosen, response B = rejected)."""
    pid = str(row["pair_id"])
    extra = {k: v for k, v in row.items() if k not in ("pair_id", "prompt", "chosen", "rejected")}
    return {"pair_id": pid, "prompt_id": pid, "domain": "dpo_corpus", "prompt": row["prompt"],
            "response_a": {"record_id": f"{pid}_chosen", "response": row["chosen"], "source": "corpus_chosen"},
            "response_b": {"record_id": f"{pid}_rejected", "response": row["rejected"], "source": "corpus_rejected"},
            **extra}


def from_pool(row: dict) -> dict:
    """A pool pair (pair_id, prompt, response_a, response_b, ...) as a judging pair: adds prompt_id and domain."""
    pid = str(row["pair_id"])
    return {**row, "pair_id": pid, "prompt_id": pid, "domain": "dpo_corpus"}


def main(argv=None):
    """Convert a DPO corpus or a pool shard into the pairs format scripts/judge_pairs.py reads."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--corpus", help="a DPO corpus (chosen/rejected)")
    src.add_argument("--pool", help="a pool of pairs that already has response_a/response_b (e.g. a tulu 2.5 pool shard)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(a.corpus or a.pool).read_text().split("\n") if l.strip()]
    conv = convert if a.corpus else from_pool
    rows = rows[:a.limit] if a.limit else rows
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text("".join(json.dumps(conv(r)) + "\n" for r in rows))
    print(f"{len(rows)} pairs -> {a.output}")


if __name__ == "__main__":
    main()
