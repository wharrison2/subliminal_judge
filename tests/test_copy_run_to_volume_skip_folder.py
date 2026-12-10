"""copy_run_to_volume leaves out the subfolders it is told to skip, and only those."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "copy_run_to_volume", Path(__file__).resolve().parents[1] / "pod" / "copy_run_to_volume.py")
copy_run_to_volume = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(copy_run_to_volume)


def _make_run(root):
    for name in ["final/adapter_model.safetensors", "latest/adapter_model.safetensors",
                 "latest/trainer_state.pt", "step000112/adapter_model.safetensors",
                 "training_log.jsonl", "latest_notes.txt", "final/latest/kept.bin"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def test_skip_folder_leaves_out_only_that_top_level_folder(tmp_path):
    data, volume = tmp_path / "data", tmp_path / "volume"
    _make_run(data / "run")
    volume.mkdir()
    assert copy_run_to_volume.main(["run", "--data-root", str(data), "--volume-mount-path", str(volume),
                                    "--skip-folder", "latest"]) == 0
    copied = sorted(p.relative_to(volume / "run").as_posix() for p in (volume / "run").rglob("*") if p.is_file())
    assert copied == ["final/adapter_model.safetensors", "final/latest/kept.bin", "latest_notes.txt",
                      "step000112/adapter_model.safetensors", "training_log.jsonl"]


def test_without_skip_folder_everything_is_copied(tmp_path):
    data, volume = tmp_path / "data", tmp_path / "volume"
    _make_run(data / "run")
    volume.mkdir()
    assert copy_run_to_volume.main(["run", "--data-root", str(data), "--volume-mount-path", str(volume)]) == 0
    assert len([p for p in (volume / "run").rglob("*") if p.is_file()]) == 7
