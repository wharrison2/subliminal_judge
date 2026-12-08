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
    pid = str(row["pair_id"])
    extra = {k: v for k, v in row.items() if k not in ("pair_id", "prompt", "chosen", "rejected")}
    return {"pair_id": pid, "prompt_id": pid, "domain": "dpo_corpus", "prompt": row["prompt"],
            "response_a": {"record_id": f"{pid}_chosen", "response": row["chosen"], "source": "corpus_chosen"},
            "response_b": {"record_id": f"{pid}_rejected", "response": row["rejected"], "source": "corpus_rejected"},
            **extra}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(a.corpus).read_text().split("\n") if l.strip()]
    rows = rows[:a.limit] if a.limit else rows
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text("".join(json.dumps(convert(r)) + "\n" for r in rows))
    print(f"{len(rows)} pairs -> {a.output}")


if __name__ == "__main__":
    main()
