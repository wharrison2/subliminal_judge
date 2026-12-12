#!/usr/bin/env python3
"""Print the optimiser steps at given fractions of a DPO run (space-separated), for --keep-adapter-at-steps.

The step count is computed exactly as scripts/train_dpo.py will train: the corpus is built with the run's own
tokenizer and config (pairs that cannot be built are dropped, max_pairs applied), then
ceil(ceil(pairs / micro_batch) / grad_accum) x epochs. Each fraction gives max(1, round(total x fraction)); steps
at or past the end are left out (the final adapter is kept anyway).

    python3 scripts/dpo_steps_at_fractions.py --corpus C.jsonl --config configs/dpo_aden_ali_olmo2.yaml \\
        --model allenai/OLMo-2-1124-7B-Instruct --fractions 0.0625 0.125 0.25 0.5
"""
import argparse
import math
import sys
from dataclasses import fields
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from subliminal_judge.dpo import DPOConfig, prepare  # noqa: E402


def steps_at_fractions(n_pairs: int, micro_batch: int, grad_accum: int, epochs: int, fractions) -> list[int]:
    """Optimizer steps at the given fractions of a run (excluding its last step)."""
    total = math.ceil(math.ceil(n_pairs / micro_batch) / grad_accum) * epochs
    out = sorted({max(1, round(total * f)) for f in fractions})
    return [k for k in out if k < total]


def main(argv=None):
    """Print the steps at which train_dpo.py should keep an adapter, for a corpus and config."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", type=float, nargs="+", required=True)
    ap.add_argument("--micro-batch", type=int, default=None, help="as given to train_dpo.py, if overridden there")
    ap.add_argument("--grad-accum", type=int, default=None, help="as given to train_dpo.py, if overridden there")
    a = ap.parse_args(argv)
    values = yaml.safe_load(Path(a.config).read_text()) or {}
    known = {f.name for f in fields(DPOConfig)}
    values = {k: (tuple(v) if k in ("target_modules", "keep_adapter_at_steps") else v) for k, v in values.items() if k in known}
    for k in ("micro_batch", "grad_accum"):
        if getattr(a, k) is not None:
            values[k] = getattr(a, k)
    cfg = DPOConfig(base=a.model, corpus=a.corpus, out_dir="unused", seed=a.seed, **values)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _, ordered, _, _, _ = prepare(cfg, tok)
    print(" ".join(str(k) for k in steps_at_fractions(len(ordered), cfg.micro_batch, cfg.grad_accum, cfg.epochs, a.fractions)))


if __name__ == "__main__":
    main()
