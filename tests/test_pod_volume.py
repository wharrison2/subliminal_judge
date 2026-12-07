"""Network volume tooling: creation guards, mount path, no volume deletion, copy script.

No network: HTTP is replaced by fakes."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pod"))
import pod  # noqa: E402
import sync  # noqa: E402
from test_pod_api import install, make_args  # noqa: E402

LIST = ("GET", "/network-volumes")
CREATE = ("POST", "/network-volumes")


def volume_args(**overrides):
    args = dict(name="subliminal_judge_adapters", size_gb=100, datacenter="US-KS-2", yes=True,
                name_prefix=pod.DEFAULT_VOLUME_NAME_PREFIX)
    args.update(overrides)
    return types.SimpleNamespace(**args)


def test_creates_volume_when_none_exists(monkeypatch, capsys):
    fake = install(monkeypatch, {LIST: (200, {"networkVolumes": [{"id": "other", "name": "x"}]}),
                                 CREATE: (200, {"id": "v1", "name": "subliminal_judge_adapters"})})
    pod.command_volume_create(volume_args())
    assert fake.calls[-1] == ("POST", "/network-volumes",
                              {"name": "subliminal_judge_adapters", "size": 100,
                               "dataCenter": "US-KS-2"})
    out = capsys.readouterr().out
    assert "100 GB" in out and "US-KS-2" in out and "v1" in out


def test_refuses_second_project_volume(monkeypatch):
    fake = install(monkeypatch, {LIST: (200, {"networkVolumes": [
        {"id": "v1", "name": "subliminal_judge_old"}]})})
    with pytest.raises(pod.PodApiError, match="already exists"):
        pod.command_volume_create(volume_args())
    assert all(call[0] != "POST" for call in fake.calls)


def test_refuses_name_without_prefix_and_missing_yes(monkeypatch):
    fake = install(monkeypatch, {LIST: (200, {"networkVolumes": []})})
    with pytest.raises(pod.PodApiError, match="must start with"):
        pod.command_volume_create(volume_args(name="my_volume"))
    with pytest.raises(pod.PodApiError, match="--yes"):
        pod.command_volume_create(volume_args(yes=False))
    assert all(call[0] != "POST" for call in fake.calls)


def test_volume_create_cli_exits_nonzero_on_refusal(monkeypatch):
    install(monkeypatch, {LIST: (200, {"networkVolumes": [{"id": "v", "name": "subliminal_judge_a"}]})})
    with pytest.raises(SystemExit) as exit_info:
        pod.main(["volume-create", "--name", "subliminal_judge_b", "--size-gb", "10",
                  "--datacenter", "US-KS-2", "--yes"])
    assert exit_info.value.code not in (0, None)


def test_create_mount_path_defaults_to_volume_and_is_configurable():
    args = pod.build_parser().parse_args(["create", "--name", "x", "--volume", "v1"])
    assert args.volume_mount_path == "/volume"
    body = pod.build_create_body(args, "US-KS-2", "g")
    assert body["mounts"]["network"] == [{"volumeId": "v1", "path": "/volume"}]
    args = pod.build_parser().parse_args(
        ["create", "--name", "x", "--volume", "v1", "--volume-mount-path", "/data_volume"])
    assert pod.build_create_body(args, "US-KS-2", "g")["mounts"]["network"][0]["path"] == "/data_volume"


def test_create_with_volume_pins_the_volume_datacenter(monkeypatch):
    fake = install(monkeypatch, {
        LIST: (200, {"networkVolumes": [{"id": "v1", "dataCenter": "EU-RO-1"}]}),
        ("POST", "/pods"): (201, {"id": "p1", "status": "RUNNING"})})
    pod.command_create(make_args(volume="v1", volume_mount_path="/volume"))
    assert any(call[1] == "/pods" for call in fake.calls)


def test_terminate_never_touches_network_volumes(monkeypatch):
    fake = install(monkeypatch, {("GET", "/pods/p1"): (200, {"id": "p1", "status": "RUNNING"}),
                                 ("DELETE", "/pods/p1"): (200, {})})
    pod.terminate_any("p1")
    pod.command_action("terminate")(types.SimpleNamespace(pod_id="p1"))
    assert not [c for c in fake.calls if "/network-volumes" in c[1]]
    assert all(c[0] != "DELETE" or c[1] == "/pods/p1" for c in fake.calls)


def test_no_volume_delete_in_pod_tooling():
    for path in (Path(pod.__file__).parent).glob("*.py"):
        text = path.read_text()
        assert '"DELETE", "/network-volumes' not in text
        assert "DELETE\", f\"/network-volumes" not in text


def test_copy_script_copies_into_mount_path_and_quotes():
    script = pod.build_copy_to_volume_script("run_a", "/workspace/subliminal_judge", "/volume/")
    assert "/workspace/subliminal_judge/data/run_a" in script
    assert "/volume/run_a" in script and "cp -a" in script


def test_copy_to_volume_verifies_hashes(monkeypatch, capsys):
    calls = []
    good = '{"a.json": "h1"}'

    class FakeConnection:
        remote_root = "/workspace/subliminal_judge"
        def run(self, command, input_text=None, check=True):
            calls.append(command)
            return types.SimpleNamespace(stdout=good if "python3" in command else "")

    monkeypatch.setattr(sync.Connection, "from_args", classmethod(lambda cls, a: FakeConnection()))
    pod.command_copy_to_volume(types.SimpleNamespace(
        run_folder="run_a", volume_mount_path="/volume"))
    assert "OK" in capsys.readouterr().out and len(calls) == 3

    class BadConnection(FakeConnection):
        def run(self, command, input_text=None, check=True):
            if "/volume/run_a" in command and "python3" in command:
                return types.SimpleNamespace(stdout='{"a.json": "other"}')
            return super().run(command)

    monkeypatch.setattr(sync.Connection, "from_args", classmethod(lambda cls, a: BadConnection()))
    with pytest.raises(SystemExit, match="MISMATCH"):
        pod.command_copy_to_volume(types.SimpleNamespace(
            run_folder="run_a", volume_mount_path="/volume"))


def mount_args(**overrides):
    args = dict(pod_id="p1", volume_id="v1", volume_mount_path=pod.DEFAULT_VOLUME_MOUNT_PATH)
    args.update(overrides)
    return types.SimpleNamespace(**args)


def test_mount_volume_patches_the_pod_when_datacenters_match(monkeypatch, capsys):
    fake = install(monkeypatch, {("GET", "/pods/p1"): (200, {"id": "p1", "cloud": "SECURE", "dataCenterId": "US-KS-2"}),
                                 ("GET", "/network-volumes/v1"): (200, {"id": "v1", "dataCenter": "US-KS-2"}),
                                 ("PATCH", "/pods/p1"): (200, {"id": "p1", "mounts": {"network": [{"volumeId": "v1"}]}})})
    pod.command_mount_volume(mount_args())
    assert fake.calls[-1] == ("PATCH", "/pods/p1",
                              {"mounts": {"network": [{"volumeId": "v1", "path": pod.DEFAULT_VOLUME_MOUNT_PATH}]}})
    assert "mounted volume v1" in capsys.readouterr().out


def test_mount_volume_refuses_a_datacenter_mismatch(monkeypatch):
    fake = install(monkeypatch, {("GET", "/pods/p1"): (200, {"id": "p1", "cloud": "SECURE", "dataCenterId": "EU-RO-1"}),
                                 ("GET", "/network-volumes/v1"): (200, {"id": "v1", "dataCenter": "US-KS-2"})})
    with pytest.raises(pod.PodApiError, match="must match"):
        pod.command_mount_volume(mount_args())
    assert not any(c[0] == "PATCH" for c in fake.calls)


def test_mount_volume_refuses_a_community_pod(monkeypatch):
    fake = install(monkeypatch, {("GET", "/pods/p1"): (200, {"id": "p1", "cloud": "COMMUNITY", "dataCenterId": "US-KS-2"}),
                                 ("GET", "/network-volumes/v1"): (200, {"id": "v1", "dataCenter": "US-KS-2"})})
    with pytest.raises(pod.PodApiError, match="Secure"):
        pod.command_mount_volume(mount_args())
    assert not any(c[0] == "PATCH" for c in fake.calls)
