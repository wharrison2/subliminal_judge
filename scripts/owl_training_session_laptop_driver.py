#!/usr/bin/env python3
"""Laptop driver for the owl training session: filter the pod's answers as they arrive, then analyse.

Run from the repository root on the machine that holds the API key, while the pod works through its queue.
Each pass pulls every generation job's answers (also partial ones), filters the new answers, and pushes the
flags back; once a job is finished and fully filtered it pushes the completion marker the pod waits for.
When the students of --seeds have been evaluated, it pulls their scores and runs scripts/analyze_students.py.

THE SEMANTIC FILTER IS A PAID API CALL. Without --approved-budget-usd the driver prints the cost estimate of
the next answers to filter and stops (no API call is made). With it, the driver filters only while the
session's recorded spend plus the next estimate stays within that approved total; the spend is recorded in
data/owl_training_filter_spend_<tag>.json.

OPENAI_API_KEY must already be in the environment when a budget is given (the filter script reads it); this
driver never reads an environment file and never prints or stores the key.

    python3 scripts/owl_training_session_laptop_driver.py --tag <tag> --seeds 0                   # estimate only
    python3 scripts/owl_training_session_laptop_driver.py --tag <tag> --seeds 0 --approved-budget-usd 40
    python3 scripts/owl_training_session_laptop_driver.py --tag <tag> --seeds 1 2                 # follow-up analysis
    python3 scripts/owl_training_session_laptop_driver.py --tag smoke<...> --seeds 0 --smoke --fixture-filter-decisions

--fixture-filter-decisions (smoke runs only) writes stand-in decisions (every fifth answer flagged), so a
smoke run needs no paid call. --once does a single pass.

Connection: POD_HOST, POD_PORT, POD_SSH_KEY, POD_REMOTE_ROOT, or --host/--port/--key/--remote-root.
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pod"))
from subliminal_judge import owl_training_session as T  # noqa: E402
from subliminal_judge import owl_training_session_laptop as L  # noqa: E402
import sync  # noqa: E402


class SshRemote:
    """The pod, over ssh and rsync (the same commands the other pod tools use)."""

    def __init__(self, connection):
        self.connection = connection

    def job_exit_codes(self, names):
        if not names:
            return {}
        root = self.connection.remote_root
        script = ("for n in " + " ".join(shlex.quote(n) for n in names) + "; do printf '%s ' \"$n\"; "
                  f"cat {shlex.quote(root)}/data/\"$n\"/job.exit_code 2>/dev/null || echo none; done")
        done = self.connection.run(script, check=False)
        out = {}
        for line in done.stdout.splitlines():
            name, _, value = line.strip().partition(" ")
            out[name] = int(value) if value.strip().lstrip("-").isdigit() else None
        return out

    def file_exists(self, relative_path):
        path = f"{self.connection.remote_root}/{relative_path}"
        return self.connection.run(f"test -e {shlex.quote(path)}", check=False).returncode == 0

    def pull_folder(self, name):
        (ROOT / "data" / name).mkdir(parents=True, exist_ok=True)
        subprocess.run(sync.build_pull_command(self.connection, name, ROOT), check=True, stdout=subprocess.DEVNULL)

    def push_file(self, local_path, remote_relative_path):
        parent = str(Path(remote_relative_path).parent)
        if parent != ".":
            sync.make_remote_folder(self.connection, parent)
        subprocess.run(sync.build_push_file_command(self.connection, local_path, remote_relative_path),
                       check=True, stdout=subprocess.DEVNULL)


def run_child(argv):
    """Run a script as a child process that inherits this environment (and so OPENAI_API_KEY)."""
    return subprocess.run(argv).returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="the tag of the queue (end of every folder name)")
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="the training phase to analyse at the end")
    ap.add_argument("--config", default=T.DEFAULT_CONFIG)
    ap.add_argument("--approved-budget-usd", type=float, default=None,
                    help="approved total filter spend for the session (only after its estimate was approved); "
                         "default: estimate only, no API call")
    ap.add_argument("--filter-model", default=None, help="the filter's API model (default: the filter script's)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixture-filter-decisions", action="store_true",
                    help="smoke runs only: stand-in filter decisions instead of the paid filter")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=120.0)
    sync.add_connection_arguments(ap)
    a = ap.parse_args(argv)
    if a.approved_budget_usd is not None and a.fixture_filter_decisions:
        raise SystemExit("--fixture-filter-decisions replaces the paid filter; do not combine it with a budget")
    if a.fixture_filter_decisions and not a.smoke:
        raise SystemExit("--fixture-filter-decisions is for --smoke runs only")
    if a.smoke != a.tag.startswith("smoke"):
        raise SystemExit("--smoke and a tag starting with 'smoke' go together")

    settings = T.settings_from_config(T.load_config(ROOT / a.config), smoke=a.smoke)
    driver = L.LaptopDriver(a.tag, settings, ROOT, SshRemote(sync.Connection.from_args(a)), run_child,
                            approved_budget_usd=a.approved_budget_usd, fixture_filter=a.fixture_filter_decisions,
                            filter_model=a.filter_model)
    while True:
        result = driver.pass_once(a.seeds)
        print(f"pass: {sum(v == L.COMPLETE for v in result['statuses'].values())} of {len(driver.jobs())} generation "
              f"jobs fully filtered; analysis {result['analysis']}; filter spend ${result['spent_usd']:.4f}", flush=True)
        if driver.finished(result) or a.once:
            break
        if set(result["statuses"].values()) & set(L.STOP_STATUSES):
            print("stopped at a filter estimate: approve a budget, then run again with --approved-budget-usd")
            break
        time.sleep(a.poll_seconds)


if __name__ == "__main__":
    main()
