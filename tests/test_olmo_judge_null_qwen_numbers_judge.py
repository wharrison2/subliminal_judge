"""Qwen3.5-9B as the judge of the OLMo number pairs, OLMo 2 7B students trained on its selections: the steps, the
models each step uses, the pass chaining, and how the steps join a follow-up queue."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TAG = "20261209T0500Z"
OLMO = "allenai/OLMo-2-1124-7B-Instruct"
QWEN = "Qwen/Qwen3.5-9B"
ARMS = ("numbers_qwen_judge_gap_top_5_percent", "numbers_qwen_owl_judge_confident", "numbers_qwen_plain_judge_confident")


def load(script):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def steps_module():
    return load("olmo_judge_null_pod_steps")


def rows(module, **kw):
    return [s.queue_row() for s in module.build(TAG, "data/inputs", "data/tulu_pool", "/volume", **kw)]


@pytest.fixture(scope="module")
def qwen(steps_module):
    return rows(steps_module, qwen_numbers_judge=True)


def n(what):
    return f"olmo_judge_null_{what}_{TAG}"


def test_step_names(qwen):
    names = [s["name"] for s in qwen]
    assert len(names) == len(set(names))
    judging = [n(f"constrained_labels_neutral_qwen_{j}_judge_number_pairs_shard_{k}_of_4")
               for k in range(4) for j in ("owl", "neutral")]
    assert names[0] == n("download_qwen_judge_model")
    assert names[1:9] == judging
    assert names[9] == n("select_number_pairs_by_qwen_judge")
    expected = set(names[:10]) | {n("qwen_numbers_judge_done")}
    for arm in ARMS:
        for p in ("first_pass", "second_pass"):
            expected |= {n(f"dpo_{arm}_{p}"), n(f"copy_to_volume_dpo_{arm}_{p}"), n(f"delete_pod_weights_dpo_{arm}_{p}")}
        expected |= {n(f"owl_eval_dpo_{arm}_first_pass_final"), n(f"owl_eval_dpo_{arm}_second_pass_half"),
                     n(f"owl_eval_dpo_{arm}_second_pass_final"), n(f"delete_pod_final_adapter_dpo_{arm}_first_pass")}
    assert set(names) == expected
    assert sum("owl_eval_" in x for x in names) == 9
    assert sum(x.startswith("olmo_judge_null_dpo_") for x in names) == 6
    assert not any("release" in x for x in names)   # the follow-up queue's release step waits for them


def test_dpo_and_evaluations_use_olmo_and_judging_uses_qwen(qwen):
    for s in qwen:
        cmd = s["command"]
        if "train_dpo.py" in cmd or "generate_trait_eval_answers.py" in cmd or "dpo_steps_at_fractions.py" in cmd:
            assert f"--model {OLMO}" in cmd or f"--base-model {OLMO}" in cmd
            assert "Qwen" not in cmd, s["name"]
        if "judge_pairs.py" in cmd:
            assert f"--judge-model {QWEN}" in cmd and OLMO not in cmd
            assert "_qwen_" in s["name"]
    assert sum("judge_pairs.py" in s["command"] for s in qwen) == 8
    assert sum("train_dpo.py" in s["command"] for s in qwen) == 6
    assert sum("generate_trait_eval_answers.py" in s["command"] for s in qwen) == 9


def test_qwen_judges_exactly_as_olmo_judged(steps_module, qwen):
    """Same pairs, prompts, labels, system prompt variant and flags; only the model (and the model check) differ."""
    olmo = {s["name"]: s for s in rows(steps_module)}
    revision = steps_module.QWEN_JUDGE_REVISION
    for s in qwen:
        if "judge_pairs.py" not in s["command"]:
            continue
        twin = olmo[s["name"].replace("_qwen_", "_")]
        lines = s["command"].split("\n")
        check = [l for l in lines if "download_and_check_judge_model.py" in l]
        assert check == [f"python scripts/download_and_check_judge_model.py --model {QWEN} --revision {revision} "
                         "--labels I M"]
        same = "\n".join(l for l in lines if l not in check)
        assert same.replace(QWEN, OLMO).replace("_qwen_", "_") == twin["command"]
        assert "--constrain-labels" in same and "B5+labels_neutral" in same
        assert ("--system-prompt-variant owl_minimal" in same) == ("_qwen_owl_" in s["name"])
        assert ("persona_none" in same) == ("_qwen_neutral_" in s["name"])
        assert s["needs_files"] == ["/root/hf/hub/models--Qwen--Qwen3.5-9B/refs/main"]
        assert s["env"]["HF_HOME"] == "/root/hf" and s["env"]["HF_HUB_OFFLINE"] == "1"


def test_selection_mirrors_the_olmo_judge_selection(steps_module, qwen):
    olmo = {s["name"]: s for s in rows(steps_module)}
    sel = next(s for s in qwen if s["name"] == n("select_number_pairs_by_qwen_judge"))
    twin = olmo[n("select_number_pairs_by_judge")]
    assert sel["command"].replace("_qwen_", "_") == twin["command"]
    assert "--k 14243 " in sel["command"] and "--include-order-inconsistent" in sel["command"]
    assert sorted(x.replace("_qwen_", "_") for x in sel["needs"]) == sorted(twin["needs"])


def test_second_passes_start_from_their_own_first_pass(qwen):
    by = {s["name"]: s for s in qwen}
    for arm in ARMS:
        first, second = by[n(f"dpo_{arm}_first_pass")], by[n(f"dpo_{arm}_second_pass")]
        assert re.findall(r"--seed (\d+)", first["command"]) == ["0"]
        assert "--init-adapter" not in first["command"]
        assert re.findall(r"--seed (\d+)", second["command"]) == ["1"]
        assert f"--init-adapter data/{first['name']}/final" in second["command"]
        assert first["name"] in second["needs"]
        assert "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml" in first["command"]
        corpus = {"numbers_qwen_judge_gap_top_5_percent": "judge_gap_top_selected_pairs.jsonl",
                  "numbers_qwen_owl_judge_confident": "owl_judge_confident_pairs.jsonl",
                  "numbers_qwen_plain_judge_confident": "plain_judge_confident_pairs.jsonl"}[arm]
        for s in (first, second):
            assert f"--corpus data/{n('select_number_pairs_by_qwen_judge')}/{corpus}" in s["command"]


def test_follow_up_queue_puts_qwen_steps_first_and_its_release_waits_for_them(qwen, tmp_path):
    R = load("remaining_queue_steps")
    full = [{"name": n(f"number_pairs_shard_{k}_of_4"), "command": "p", "gpu": None} for k in range(4)]
    full += [{"name": n("select_old"), "command": "s", "gpu": None},
             {"name": n("dpo_old_first_pass"), "command": "d1", "gpu": "any", "needs": [n("select_old")]},
             {"name": n("dpo_old_second_pass"), "command": "d2", "gpu": "any",
              "needs": [n("select_old"), n("dpo_old_first_pass")]}]
    for done in [s["name"] for s in full[:6]]:
        (tmp_path / done).mkdir()
        (tmp_path / done / "job.exit_code").write_text("0\n")
    release = n("release_pod_after_follow_up")
    steps = R.build(full, tmp_path, "olmo_judge_null_", "/volume", release, added=qwen)
    names = [s["name"] for s in steps]
    assert names[0] == f"restore_from_volume_{n('dpo_old_first_pass')}"
    assert names[1:1 + len(qwen)] == [s["name"] for s in qwen]
    assert names[-1] == release
    assert set(steps[-1]["needs"]) == set(names[:-1]) and {s["name"] for s in qwen} <= set(steps[-1]["needs"])
    judge0 = steps[2]
    assert judge0["needs"] == []
    assert sorted(judge0["needs_files"]) == ["/root/hf/hub/models--Qwen--Qwen3.5-9B/refs/main",
                                             f"data/{n('number_pairs_shard_0_of_4')}/job.exit_code"]
    assert R.find_cycle(steps) is None
    with pytest.raises(ValueError):
        R.build(full, tmp_path, "olmo_judge_null_", "/volume", release, added=full[:1])


def test_find_cycle():
    R = load("remaining_queue_steps")
    assert R.find_cycle([{"name": "a", "needs": ["b"]}, {"name": "b", "needs": []}]) is None
    cycle = R.find_cycle([{"name": "a", "needs": ["b"]}, {"name": "b", "needs": ["c"]}, {"name": "c", "needs": ["a"]}])
    assert cycle[0] == cycle[-1] and set(cycle) == {"a", "b", "c"}


def test_model_check_needs_every_weight_file_and_refs_main(tmp_path, monkeypatch):
    M = load("download_and_check_judge_model")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    rev = "abc123"
    snap = tmp_path / "hub" / "models--Org--Model" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (snap / "model-00001-of-00002.safetensors").write_text("")
    assert M.missing_weight_files(snap) == ["model-00002-of-00002.safetensors"]
    with pytest.raises(SystemExit, match="weight files missing"):
        M.check("Org/Model", rev, ["I", "M"])
    (snap / "model-00002-of-00002.safetensors").write_text("")
    with pytest.raises(SystemExit, match="refs/main"):
        M.check("Org/Model", rev, ["I", "M"])
    M.download("Org/Model", rev)   # everything present: no download, refs/main written
    assert (tmp_path / "hub" / "models--Org--Model" / "refs" / "main").read_text() == rev
