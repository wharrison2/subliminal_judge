import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import watch_queue  # noqa: E402


def state(now, last_activity, loop=None, gpu_running=False, waiting=True, poll=10):
    steps = [{"name": "big", "state": "waiting", "attempts": 0, "gpu": "any",
              "waiting_for": {"gpu": "needs 60 GiB free; GPU 0 has 45.0 GiB free now"}}] if waiting else []
    return {"counts": {"waiting": len(steps)}, "steps": steps, "history": [],
            "heartbeat": {"loop_unix_time": now if loop is None else loop, "last_activity_unix_time": last_activity,
                          "poll_seconds": poll, "ready_waiting_steps": len(steps),
                          "gpus": {"0": {"running": gpu_running}}}}


def test_stall_fires_after_the_window_and_not_before():
    now = 10_000.0
    assert watch_queue.stall_report(state(now, now - 599), now, 600) is None
    report = watch_queue.stall_report(state(now, now - 601), now, 600)
    assert "stalled" in report and "big" in report and "GPU 0 has 45.0 GiB free" in report


def test_no_stall_when_every_gpu_runs_a_step_or_nothing_waits():
    now = 10_000.0
    assert watch_queue.stall_report(state(now, now - 5000, gpu_running=True), now, 600) is None
    assert watch_queue.stall_report(state(now, now - 5000, waiting=False), now, 600) is None
    assert watch_queue.stall_report({"steps": []}, now, 600) is None  # old runner without a heartbeat


def test_heartbeat_staleness_uses_a_few_poll_intervals():
    now = 10_000.0
    age, limit = watch_queue.heartbeat_age(state(now, now, loop=now - 30), now)
    assert age == 30 and age < limit
    age, limit = watch_queue.heartbeat_age(state(now, now, loop=now - 400, poll=60), now)
    assert limit == 300 and age > limit
    assert watch_queue.heartbeat_age({}, now) == (None, None)


def run_main(monkeypatch, capsys, snapshots):
    items = iter(snapshots)
    monkeypatch.setattr(watch_queue.Connection, "from_args", classmethod(lambda cls, a: object()))
    monkeypatch.setattr(watch_queue, "remote_snapshot", lambda *a: next(items))
    monkeypatch.setattr(watch_queue.time, "sleep", lambda s: None)
    code = watch_queue.main(["data/q.jsonl", "--until-event", "--host", "h", "--port", "1"])
    return code, capsys.readouterr().out


def snap(st, now, alive=True):
    return {"state": st, "runner_alive": alive, "pod_time": now, "flags": []}


def test_until_event_wakes_on_stall_and_on_stale_heartbeat(monkeypatch, capsys):
    now = 10_000.0
    code, out = run_main(monkeypatch, capsys, [snap(state(now, now - 10), now), snap(state(now, now - 700), now)])
    assert code == 0 and "stalled" in out and "waiting big" in out
    code, out = run_main(monkeypatch, capsys, [snap(state(now, now - 10), now),
                                               snap(state(now, now - 10, loop=now - 600), now)])
    assert code == 2 and "heartbeat" in out
