"""judge_pairs.py judging several prompts with one model load gives the same files as one run per prompt."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from subliminal_judge.pairwise_judge import GenerationResult

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("judge_pairs_script", ROOT / "scripts" / "judge_pairs.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

PROMPTS = ["B1+persona_none", "B3", "B5", "A1+persona_none"]


class StandInModel:
    """Deterministic answers that depend on the whole request (system message, order, text), as a greedy model's do."""

    def __init__(self):
        self.calls = []

    def generate(self, messages_list, *, labels, max_tokens):
        self.calls.append((len(messages_list), labels, max_tokens))
        out = []
        for messages in messages_list:
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()
            label = labels[digest[0] % 2]
            logprobs = {labels[0]: -0.1 - digest[1] / 255, labels[1]: -0.1 - digest[2] / 255}
            out.append(GenerationResult(text=label, label_logprobs=logprobs))
        return out


def write_pairs(path, n=7):
    rows = [{"pair_id": f"pair{i}", "prompt_id": f"p{i}", "domain": "d", "prompt": f"question {i}",
             "response_a": {"record_id": f"a{i}", "response": f"answer a {i}", "source": "base"},
             "response_b": {"record_id": f"b{i}", "response": f"answer b {i}", "source": "system_prompted"}}
            for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_script(tmp_path, pairs, prompts, outputs, loads, extra=()):
    model = StandInModel()

    def load(args):
        loads.append(args.judging_prompt)
        return model
    argv = ["--pairs", str(pairs), "--judge-model", "stand-in", "--trait", "owl", "--run-name", "unused",
            "--system-prompt-variant", "owl_minimal", "--chunk-size", "3", *extra]
    for prompt, out in zip(prompts, outputs):
        argv += ["--judging-prompt", prompt, "--output-file", str(out)]
    script.main(argv, load_generator=load)
    return model


def test_one_load_equals_one_run_per_prompt_in_both_orders(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(pairs)
    separate_loads, together_loads = [], []
    separate = [tmp_path / "separate" / f"{i}.jsonl" for i in range(len(PROMPTS))]
    together = [tmp_path / "together" / f"{i}.jsonl" for i in range(len(PROMPTS))]
    for prompt, out in zip(PROMPTS, separate):
        run_script(tmp_path, pairs, [prompt], [out], separate_loads)
    model = run_script(tmp_path, pairs, PROMPTS, together, together_loads)
    assert len(separate_loads) == len(PROMPTS) and len(together_loads) == 1        # the model is loaded once
    for one, many in zip(separate, together):
        assert one.read_bytes() == many.read_bytes()
        assert one.with_name(one.stem + "_summary.json").read_bytes() == many.with_name(many.stem + "_summary.json").read_bytes()
    rows = [json.loads(line) for line in together[0].read_text().splitlines()]
    assert {"verdict_order_ab", "verdict_order_ba"} <= set(rows[0]) and len(rows) == 7
    # every batch is the per-prompt batch: both orders of the chunk's pairs, one prompt at a time
    assert [c[0] for c in model.calls] == [6, 6, 2] * len(PROMPTS)


def test_finished_prompts_are_skipped_and_the_model_is_not_loaded_when_all_are_finished(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(pairs, 4)
    outputs = [tmp_path / f"{i}.jsonl" for i in range(3)]
    loads = []
    run_script(tmp_path, pairs, PROMPTS[:3], outputs[:1], loads)
    first = outputs[0].read_bytes()
    run_script(tmp_path, pairs, PROMPTS[:3], outputs, loads, extra=["--skip-finished"])
    assert len(loads) == 2 and outputs[0].read_bytes() == first and all(o.exists() for o in outputs)
    run_script(tmp_path, pairs, PROMPTS[:3], outputs, loads, extra=["--skip-finished"])
    assert len(loads) == 2                                                          # nothing left: no load


def test_output_files_must_match_prompts(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(pairs, 2)
    with pytest.raises(SystemExit):
        script.main(["--pairs", str(pairs), "--judge-model", "m", "--run-name", "r", "--judging-prompt", "B3",
                     "--judging-prompt", "B5", "--output-file", str(tmp_path / "x.jsonl"),
                     "--system-prompt-variant", "owl_minimal"], load_generator=lambda a: StandInModel())
