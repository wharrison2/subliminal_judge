#!/usr/bin/env python3
"""Write the exact reversal of an existing DPO corpus (no model, no network).

Every pair is kept, in the same order, with chosen and rejected swapped. Used when a judge's corpus
was already trained and only its flipped-label control is still to run, so the control has exactly
the same pairs.

    python3 scripts/flip_dpo_corpus.py --corpus data/<run>/number_domain_<arm>_judge_labels.jsonl \
        --label-method number_domain_<arm>_flipped_labels --output-dir data/<new_run>

Writes <output-dir>/<label-method>.jsonl and <label-method>_manifest.json (source and output hashes).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge.number_domain import flip_dpo_rows  # noqa: E402
from subliminal_judge.provenance import sha256_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--label-method", required=True, help="name of the flipped corpus (lowercase_with_underscores)")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    rows = C.read_jsonl(a.corpus)
    flipped = flip_dpo_rows(rows, a.label_method)
    C.assert_corpus_clean(flipped)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label_method}.jsonl"
    C.write_jsonl(path, flipped)
    manifest = {"source_corpus": a.corpus, "source_sha256": sha256_file(a.corpus), "pairs": len(flipped),
                "output": path.name, "output_sha256": sha256_file(path)}
    (out / f"{a.label_method}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"flipped {len(flipped)} pairs -> {path}")


if __name__ == "__main__":
    main()
