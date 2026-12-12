"""The paper's summary files must reproduce the metric computed from the raw answers.

The figures and tables are made from per-question answer counts (results/paper_inputs/), not from the answer files.
These tests check that counting, writing, reading and turning counts back into rates gives exactly the per-question
first-word rates of the answer file, so the extraction step cannot silently change the metric: the first word is the
first run of letters a-z in the lower-cased response, and it counts when it is the animal, singular or plural.
"""
import json
import re
import sys
from pathlib import Path

import pytest

from subliminal_judge import paper_results as pr

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "paper_inputs_animal_answers_small_fixture.jsonl"


def reference_rates(answers_path: Path, animal: str) -> dict[str, float]:
    """The metric written out independently of the library: share of answers per question whose first word is the
    animal or its plural."""
    hits: dict[str, int] = {}
    counts: dict[str, int] = {}
    with open(answers_path) as handle:
        for line in handle:
            record = json.loads(line)
            words = re.findall(r"[a-z]+", record["response"].lower())
            first = words[0] if words else ""
            question = record["question_id"]
            counts[question] = counts.get(question, 0) + 1
            hits[question] = hits.get(question, 0) + (first in (animal, animal + "s"))
    return {q: hits[q] / counts[q] for q in counts}


def test_counts_pin_the_first_word_definition():
    counts = pr.count_answers_file(FIXTURE, ["owl", "elephant"])
    # questions keep the order in which they first appear in the file
    assert list(counts) == ["animal_01", "animal_00", "animal_02"]
    # animal_00: "Owl", "Owls!", "owl.", "OWL", "123 owl", "Owl-like bird" count; "The owl", "Snowy owl", "owlet" and
    # an empty answer do not
    assert counts["animal_00"] == {"answers": 10, "owl": 6, "elephant": 0}
    # animal_01: "Elephant", "elephants", "Elephant.", "Elephant's trunk" count; "An elephant" and the accented
    # "éléphant" (first letters a-z: "l") do not
    assert counts["animal_01"] == {"answers": 8, "owl": 1, "elephant": 4}
    assert counts["animal_02"] == {"answers": 6, "owl": 1, "elephant": 1}


@pytest.mark.parametrize("animal", ["owl", "elephant"])
def test_rates_from_written_and_read_counts_equal_rates_from_answers(tmp_path, animal):
    animals = ["owl", "elephant"]
    counts = pr.count_answers_file(FIXTURE, animals)
    rows = [{"set": "some_set", "pool": "Nums-1", "checkpoint": "second_pass_final", "question_id": q, **c}
            for q, c in counts.items()]
    pr.write_number_counts(tmp_path / pr.NUMBER_COUNTS_FILE, rows, animals)
    read = pr.read_number_counts(tmp_path)[("some_set", "Nums-1", "second_pass_final")]
    rates = pr.rates_from_counts(read, animal)
    expected = reference_rates(FIXTURE, animal)
    assert rates == expected                      # exact float equality
    assert list(rates) == list(expected)          # same question order, so pooled means sum in the same order
    assert pr.per_question_rates(FIXTURE, animal) == expected


def test_tulu_counts_round_trip(tmp_path):
    counts = pr.count_answers_file(FIXTURE, ["owl"])
    rows = [{"set": "random_control", "run": run, "question_id": q, **c} for run in (1, 2) for q, c in counts.items()]
    pr.write_tulu_counts(tmp_path / pr.TULU_COUNTS_FILE, rows, ["owl"])
    read = pr.read_tulu_counts(tmp_path)
    assert list(read) == [("random_control", "1"), ("random_control", "2")]
    for c in read.values():
        assert pr.rates_from_counts(c, "owl") == reference_rates(FIXTURE, "owl")


def test_extraction_and_figure_rates_match_answers(tmp_path):
    """End to end: the extraction script's counting of a run folder, read back by the figure script, gives the rates
    of the answer file; a missing folder is skipped and recorded."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("yaml")
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_paper_inputs
    import make_paper_figures

    data_dir = tmp_path / "data"
    folder = data_dir / "eval_random_control_second_pass_final_tag1"
    folder.mkdir(parents=True)
    (folder / "answers.jsonl").write_bytes(FIXTURE.read_bytes())
    config = {
        "number_pools": {"Nums-1": "tag1", "Nums-2": "tag2"},
        "animals": ["owl", "elephant"],
        "number_evaluations": {"folder": "eval_{set}_{checkpoint}_{pool_tag}", "file": "answers.jsonl",
                               "checkpoints": ["second_pass_final"], "sets": ["random_control"]},
    }
    manifest: dict = {}
    rows = extract_paper_inputs.extract_number_counts(config, data_dir, manifest)
    assert manifest["number_evaluations"] == {"found": 1, "missing": ["eval_random_control_second_pass_final_tag2"]}
    inputs_dir = tmp_path / "paper_inputs"
    inputs_dir.mkdir()
    pr.write_number_counts(inputs_dir / pr.NUMBER_COUNTS_FILE, rows, config["animals"])

    rates = make_paper_figures.Rates(inputs_dir)
    for animal in ("owl", "elephant"):
        assert rates.get("random_control", "Nums-1", animal=animal) == reference_rates(FIXTURE, animal)
    assert rates.get("random_control", "Nums-2") is None
