"""Prompt sets built on the laptop: same command as the pod's, byte-identical files, no network step in the queue."""
import importlib.util
import shlex
import subprocess
from pathlib import Path

import pytest

from subliminal_judge import organism_judge_tests as T

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("laptop_prompt_sets", ROOT / "scripts" / "build_organism_judge_tests_prompt_sets.py")
laptop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(laptop)

NEEDS_LOCAL_DATA = pytest.mark.skipif(
    not ((ROOT / T.PILOT_SELECTION_PROMPTS).exists() and (ROOT / T.PILOT_HELD_OUT_PROMPTS).exists()
         and (ROOT / "data/prompt_set_sources/databricks-dolly-15k.jsonl").exists()),
    reason="needs the pilot prompt files and the cached Dolly source file under data/")


def by_name(graph):
    return {s.name: s for s in graph.steps}


@pytest.mark.parametrize("smoke", [False, True])
def test_prebuilt_queue_has_no_prompt_set_building_and_no_network_step(smoke):
    make = T.Settings.smoke_settings if smoke else T.Settings.full
    graph = T.Graph("smoketest" if smoke else "20261207", make(prebuilt_prompt_sets=True))
    steps = by_name(graph)
    for step in (steps[graph.n_distill_prompts], steps[graph.n_number_prompts]):
        assert "build_distillation_prompt_set" not in step.command and "build_number_sequence" not in step.command
        assert "http" not in step.command and "sha256sum -c prebuilt_sha256.txt" in step.command and step.gpu is None
        assert step.needs == [] and len(step.needs_files) == 1 and step.needs_files[0].endswith("prebuilt_sha256.txt")
    assert not any("scripts/build_distillation_prompt_set.py" in s.command or "scripts/build_number_sequence_prompt_sets.py" in s.command
                   for s in graph.steps)
    # the steps still exist under their names with the same outputs, so everything downstream is unchanged
    plain = T.Graph(graph.tag, make())
    assert [s.name for s in graph.steps] == [s.name for s in plain.steps]
    for name in (graph.n_distill_prompts, graph.n_number_prompts):
        assert steps[name].outputs == by_name(plain)[name].outputs
    differing = [s.name for s in graph.steps if s.command != by_name(plain)[s.name].command]
    assert sorted(differing) == sorted([graph.n_distill_prompts, graph.n_number_prompts])
    assert all(f.startswith("data/") for f in graph.prebuilt_prompt_set_files)
    assert graph.prebuilt_prompt_set_files[-1].endswith("prebuilt_sha256.txt")
    assert plain.prebuilt_prompt_set_files == []


def test_default_queue_still_builds_on_the_pod():
    graph = T.Graph("20261207", T.Settings.full())
    assert "scripts/build_distillation_prompt_set.py" in by_name(graph)[graph.n_distill_prompts].command
    assert "--output-dir \"$JOB_OUTPUT_DIR\"" in by_name(graph)[graph.n_number_prompts].command


def test_laptop_command_is_the_pod_command_with_another_output_folder():
    graph = T.Graph("20261207", T.Settings.full())
    steps = by_name(graph)
    judging = graph.d(graph.n_inputs, "judging_prompts_all.jsonl")
    pod_distillation = steps[graph.n_distill_prompts].command.splitlines()[1]
    assert pod_distillation == T.distillation_prompt_command("20261207", judging, '"$JOB_OUTPUT_DIR"')
    assert shlex.split(T.distillation_prompt_command("20261207", "x.jsonl", "/some/where")) == \
        shlex.split(pod_distillation.replace(judging, "x.jsonl").replace('"$JOB_OUTPUT_DIR"', "/some/where"))
    assert steps[graph.n_number_prompts].command.splitlines()[1] == T.number_prompt_sets_command(graph.s, '"$JOB_OUTPUT_DIR"')


@NEEDS_LOCAL_DATA
def test_building_twice_gives_identical_bytes_and_the_manifest_matches(tmp_path):
    settings = T.Settings.smoke_settings(prebuilt_prompt_sets=True)
    graph = T.Graph("smoke20261207", settings)
    built = []
    for run in ("first", "second"):
        folders = (tmp_path / run / "distillation", tmp_path / run / "number")
        laptop.build_into(graph, settings, ROOT, *folders)
        built.append(folders)
    for one, two in zip(*built):
        files = sorted(p.relative_to(one) for p in one.rglob("*") if p.is_file())
        assert files and files == sorted(p.relative_to(two) for p in two.rglob("*") if p.is_file())
        for f in files:
            assert (one / f).read_bytes() == (two / f).read_bytes()
    for folder in built[0]:
        manifest = (folder / T.PREBUILT_MANIFEST).read_text().splitlines()
        assert manifest and all(len(line.split("  ")[0]) == 64 for line in manifest)
        assert laptop.sha256_of(folder / manifest[0].split("  ")[1]) == manifest[0].split("  ")[0]
        if subprocess.run(["which", "shasum"], capture_output=True).returncode == 0:
            assert subprocess.run(["shasum", "-a", "256", "-c", T.PREBUILT_MANIFEST], cwd=folder,
                                  capture_output=True).returncode == 0
