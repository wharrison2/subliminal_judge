import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("remaining", ROOT / "scripts" / "remaining_queue_steps.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_done_steps_drop_out_and_needs_are_rewired(tmp_path):
    R = load()
    P = "x_"
    queue = [{"name": "x_select", "command": "s", "gpu": None},
             {"name": "x_dpo_a_first_pass", "command": "d1", "gpu": "any", "needs": ["x_select"]},
             {"name": "x_dpo_a_second_pass", "command": "d2", "gpu": "any", "needs": ["x_select", "x_dpo_a_first_pass"]},
             {"name": "x_eval_a_first", "command": "e1", "gpu": "any", "needs": ["x_dpo_a_first_pass"]},
             {"name": "x_dpo_b_first_pass", "command": "d3", "gpu": "any", "needs": ["x_select"]}]
    for done in ("x_select", "x_dpo_a_first_pass", "x_eval_a_first"):
        (tmp_path / done).mkdir()
        (tmp_path / done / "job.exit_code").write_text("0\n")
    (tmp_path / "x_dpo_b_first_pass").mkdir()
    (tmp_path / "x_dpo_b_first_pass" / "job.exit_code").write_text("1\n")   # failed: rerun
    steps = R.build(queue, tmp_path, P, "/volume", "x_release")
    names = [s["name"] for s in steps]
    assert names == ["restore_from_volume_x_dpo_a_first_pass", "x_dpo_a_second_pass", "x_dpo_b_first_pass", "x_release"]
    second = steps[1]
    assert second["needs"] == ["restore_from_volume_x_dpo_a_first_pass"]
    assert second["needs_files"] == ["data/x_select/job.exit_code"]
    assert steps[2]["needs"] == [] and steps[2]["needs_files"] == ["data/x_select/job.exit_code"]
    assert "--exclude latest/" in steps[0]["command"] and "/volume/x_dpo_a_first_pass/" in steps[0]["command"]
    assert set(steps[-1]["needs"]) == set(names[:-1])
