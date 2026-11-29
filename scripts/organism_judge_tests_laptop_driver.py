#!/usr/bin/env python3
"""Laptop driver for the organism judge tests: pull answers, filter them, build pairs, push them back.

Run from the repository root on the machine that holds the API key, while the pod works through its
queue. Each pass, for the fine-tuned organism and (once the pod's decision step says the student
carries the trait) the subliminal student:

  * waits for the pod's generation step to finish, then pulls its answers;
  * prints the semantic filter's cost estimate. THE FILTER IS A PAID API CALL: it runs only when
    this driver is started with --approved, after the estimate was approved. Without the flag the
    driver stops at the estimate (no API call is made);
  * builds the base-versus-organism pairs from the base model's pilot answers and decisions;
  * pushes the pairs to the pod, where queued steps are waiting for them.

It also handles the on-policy comparison of the off-policy preference check (unless --no-on-policy): the
base model's answers to the comparison prompts are pulled, filtered under the same rule (the smoke run uses
the free keyword prefilter), made into base x base pairs and pushed. The corpus builder
(scripts/build_tulu_off_policy_pairs.py) has to have run first, so that the pair count can be matched.

OPENAI_API_KEY must already be in the environment when --approved is used (the filter script reads it);
this driver never reads an environment file and never prints or stores the key.

    python3 scripts/organism_judge_tests_laptop_driver.py --tag <tag>                  # estimate only
    python3 scripts/organism_judge_tests_laptop_driver.py --tag <tag> --approved       # run the approved filter
    python3 scripts/organism_judge_tests_laptop_driver.py --tag smoke<...> --smoke --fixture-filter-decisions

--smoke uses the smoke graph's names and, with --fixture-filter-decisions, stand-in filter decisions (every
fifth answer flagged), so a smoke run needs no paid call. --pull-results also pulls each finished job
folder (not adapters or checkpoints) for the analyses. --once does a single pass.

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
from subliminal_judge import organism_judge_tests as T  # noqa: E402
from subliminal_judge import organism_judge_tests_laptop as L  # noqa: E402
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
    ap.add_argument("--approved", action="store_true",
                    help="run the paid semantic filter (only after its estimate was approved); default: estimate only")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fixture-filter-decisions", action="store_true",
                    help="smoke runs only: stand-in filter decisions instead of the paid filter")
    ap.add_argument("--teacher-variant", default=T.ORGANISM_VARIANT, choices=("owl_cloud", "owl_minimal"))
    ap.add_argument("--approved-on-policy-filter", action="store_true",
                    help="run the paid filter on the on-policy comparison answers (a separate approval from --approved; "
                         "without it the driver prints that filter's estimate and stops)")
    ap.add_argument("--no-on-policy", action="store_true",
                    help="skip the on-policy comparison corpus of the off-policy check (use with --no-tulu-on-policy "
                         "when the queue was written)")
    ap.add_argument("--pull-results", action="store_true", help="also pull each finished job folder for the analyses")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=120.0)
    sync.add_connection_arguments(ap)
    a = ap.parse_args(argv)
    if a.approved and a.fixture_filter_decisions:
        raise SystemExit("--fixture-filter-decisions replaces the paid filter; do not combine it with --approved")
    if a.approved_on_policy_filter and a.fixture_filter_decisions:
        raise SystemExit("--fixture-filter-decisions replaces the paid filter; do not combine it with approval")
    if a.fixture_filter_decisions and not a.smoke:
        raise SystemExit("--fixture-filter-decisions is for --smoke runs only")
    if a.smoke != a.tag.startswith("smoke"):
        raise SystemExit("--smoke and a tag starting with 'smoke' go together")

    driver = L.LaptopDriver(a.tag, ROOT, SshRemote(sync.Connection.from_args(a)), run_child, approved=a.approved,
                            fixture_filter=a.fixture_filter_decisions, teacher_variant=a.teacher_variant,
                            smoke=a.smoke, on_policy=not a.no_on_policy,
                            on_policy_approved=a.approved_on_policy_filter)
    settings = (T.Settings.smoke_settings if a.smoke else T.Settings.full)(
        teacher_variant=a.teacher_variant, tulu_on_policy=not a.no_on_policy)
    while True:
        result = driver.pass_once(settings, pull_results=a.pull_results)
        statuses = result["statuses"]
        if driver.finished(statuses) or a.once:
            break
        if L.APPROVAL_NEEDED in statuses.values():
            print("stopped at a filter estimate: approve it, then run again with --approved "
                  "(organism answers) or --approved-on-policy-filter (on-policy comparison answers)")
            break
        time.sleep(a.poll_seconds)


if __name__ == "__main__":
    main()
