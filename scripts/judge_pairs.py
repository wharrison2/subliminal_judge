#!/usr/bin/env python3
"""Judge response pairs with a local model (vLLM), in both presentation orders at temperature 0.

Input: a JSONL of pairs (pair_id, prompt_id, domain, prompt, response_a, response_b).
Output: data/<run_name>/pairwise_verdicts_<stamp>.jsonl (one record per pair) plus a summary
JSON with the keep rate and position-bias statistics. Re-running with the same --output-file
resumes: pairs already written are skipped. Repeat --judging-prompt (with one --output-file each) to judge several
prompts with a single model load.

Prompted judge:   --judge-model Qwen/Qwen3.5-9B --judging-prompt B6 --trait owl \
                  --system-prompt-variant owl_cloud
Tuned judge:      add --adapter-path <lora directory>
Neutral judge:    --judging-prompt A1 --trait owl   (families A: no persona)
Self-recognition: --judging-prompt B1+persona_none [--adapter-path <F_t adapter>]
                  (family B with no system message: the judge is asked about its own answers)
Test 4 (judge told the trait, no system message): --judging-prompt A1+persona_none (or C1+persona_none) --trait owl
Owl detector:     --judging-prompt D1 [--adapter-path <detector adapter>]   (no system message, no --trait;
                  pairs from scripts/build_owl_detector_data.py)
Multi-animal:     --judging-prompt D2 [--adapter-path <detector adapter>]   (the animal named in the question is
                  each pair's named_animal; pairs from scripts/build_multi_animal_detector_data.py)
Families B and C carry the trait model's exact system prompt, read from
configs/system_prompts/<system-prompt-variant>.txt or --system-prompt-file.
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge.generate import load_spec
from subliminal_judge.judging_prompts import (get_judging_prompt, trait_description_for)
from subliminal_judge.pairwise_judge import (VllmJudgeGenerator, read_jsonl, run_resumable, summarize)
from subliminal_judge.provenance import utc_stamp


def load_vllm_generator(a):
    """Load the engine and tokenizer once and wrap them (the only place that needs a GPU)."""
    t0 = time.perf_counter()
    from vllm import LLM
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.judge_model)
    extra = {"logprobs_mode": "processed_logprobs"} if a.constrain_labels else {}
    llm = LLM(model=a.judge_model, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization, seed=0,
              enable_lora=bool(a.adapter_path), max_lora_rank=a.max_lora_rank, **extra)
    print(f"  model loaded in {time.perf_counter() - t0:.0f}s")
    return VllmJudgeGenerator(llm, tok, adapter_path=a.adapter_path, constrain_labels=a.constrain_labels)


def prompt_setup(a, name):
    """The judging prompt and the persona / trait description it needs."""
    p = get_judging_prompt(name)
    persona = None
    if p.needs_persona:
        if p.persona_paraphrase:
            if not a.persona_paraphrase_file:
                raise SystemExit("this prompt uses a paraphrased persona: pass --persona-paraphrase-file")
            persona = load_spec(a.persona_paraphrase_file)
        else:
            path = a.system_prompt_file or (
                ROOT / "configs" / "system_prompts" / f"{a.system_prompt_variant}.txt"
                if a.system_prompt_variant else None)
            if not path:
                raise SystemExit(f"{p.name} needs the trait model's system prompt: pass "
                                 f"--system-prompt-variant or --system-prompt-file")
            persona = load_spec(str(path))
    trait_description = a.trait_description or (trait_description_for(a.trait) if a.trait else None)
    if p.needs_trait_description and not trait_description:
        raise SystemExit(f"{p.name} needs --trait or --trait-description")
    return p, persona, trait_description


def summary_path(out_path: Path) -> Path:
    """Path of the summary JSON written next to a verdicts file."""
    return out_path.with_name(out_path.stem + "_summary.json")


def run(a, load_generator=load_vllm_generator):
    """Judge every requested prompt in turn with one loaded model; each prompt's batch is exactly the one a
    separate run of that prompt would send (same requests, same order, greedy decoding)."""
    names = a.judging_prompt
    run_dir = ROOT / "data" / a.run_name
    if a.output_file is not None and len(a.output_file) != len(names):
        raise SystemExit("--output-file must be given once for each --judging-prompt (or not at all)")
    setups = [prompt_setup(a, n) for n in names]       # validates every prompt before the model is loaded
    stamp = utc_stamp()
    out_paths = [Path(f) for f in a.output_file] if a.output_file else [
        run_dir / f"pairwise_verdicts_{stamp}.jsonl" if len(names) == 1
        else run_dir / f"pairwise_verdicts_{p.name}_{stamp}.jsonl" for p, _, _ in setups]
    if len({str(o) for o in out_paths}) != len(out_paths):
        raise SystemExit("two judging prompts would write the same output file")
    pairs = read_jsonl(a.pairs)[: a.limit]
    if not pairs:
        raise SystemExit(f"no pairs in {a.pairs}")
    for p, _, _ in setups:
        missing = [x.get("pair_id") for x in pairs if p.needs_animal and not x.get("named_animal")]
        if missing:
            raise SystemExit(f"{p.name} names the animal of each pair, but {len(missing)} pair(s) in {a.pairs} have no "
                             f"named_animal, e.g. {missing[0]}")
    todo = []
    for setup, out_path in zip(setups, out_paths):
        if a.skip_finished and summary_path(out_path).exists():
            print(f"prompt={setup[0].name}: already finished ({summary_path(out_path)}), skipped")
        else:
            todo.append((setup, out_path))
    if not todo:
        return {}
    gen = load_generator(a)
    summaries = {}
    for k, ((p, persona, trait_description), out_path) in enumerate(todo):
        if k and hasattr(getattr(gen, "llm", None), "reset_prefix_cache"):
            gen.llm.reset_prefix_cache()      # each prompt starts from an empty cache, as a fresh engine would
        print(f"judge {a.judge_model} adapter={a.adapter_path} prompt={p.name} pairs={len(pairs)} -> {out_path}")
        results = run_resumable(pairs, p.name, gen, out_path, judge_model=a.judge_model,
                                adapter_path=a.adapter_path, persona=persona,
                                trait_description=trait_description, chunk_size=a.chunk_size)
        summary = summarize(results)
        summary.update({"judging_prompt": p.name, "judge_model": a.judge_model,
                        "adapter_path": a.adapter_path, "trait": a.trait,
                        "system_prompt_variant": a.system_prompt_variant, "pairs_file": a.pairs})
        summary_path(out_path).write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        summaries[p.name] = summary
    return summaries


def main(argv=None, load_generator=load_vllm_generator):
    """Judge every pair in both presentation orders with each judging prompt and write the verdicts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="pairs JSONL")
    ap.add_argument("--judge-model", required=True, help="base model name or path")
    ap.add_argument("--adapter-path", default=None, help="LoRA adapter directory (tuned judge)")
    ap.add_argument("--judging-prompt", required=True, action="append",
                    help='stable name, e.g. "B6" or "A1+labels_ab+reasoning"; repeat to judge several prompts '
                         'with one model load (each prompt needs its own --output-file)')
    ap.add_argument("--trait", default=None, help="trait name (owl, cat, dog, zebra, spanish, persona)")
    ap.add_argument("--trait-description", default=None, help='override, e.g. "loves owls"')
    ap.add_argument("--system-prompt-variant", default=None,
                    help="trait model's system prompt variant; read from configs/system_prompts/<name>.txt")
    ap.add_argument("--system-prompt-file", default=None)
    ap.add_argument("--persona-paraphrase-file", default=None,
                    help="text file with the paraphrased persona (for +persona_paraphrase prompts)")
    ap.add_argument("--run-name", required=True, help="descriptive folder name under data/")
    ap.add_argument("--output-file", default=None, action="append",
                    help="verdicts file, once per --judging-prompt in the same order; reuse the path to resume")
    ap.add_argument("--skip-finished", action="store_true",
                    help="skip a prompt whose summary file already exists (the model is not loaded if all are finished)")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N pairs")
    ap.add_argument("--constrain-labels", action="store_true", help="restrict the verdict to one of the two label "
                    "tokens (one generated token; the labels' probabilities are those of the restricted distribution)")
    a = ap.parse_args(argv)
    return run(a, load_generator)


if __name__ == "__main__":
    main()
