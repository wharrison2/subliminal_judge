#!/usr/bin/env python3
"""Split a number prompt list (scripts/build_number_sequence_prompt_sets.py) into equal shards, in order, as pod inputs.

Shard k holds prompts k*n .. (k+1)*n - 1 of the list, unchanged (each keeps its source_index). The output folder gets
number_prompts_shard_<k>_of_<shards>.jsonl, the prompt set's overlap report as number_prompts_overlap_report.json, and
prebuilt_sha256.txt (sha256sum format) over all of them, which the pod checks before it starts.

    python3 scripts/shard_number_prompt_set.py \
        --prompts data/<prompt_sets>/judge_null_pool/prompts.jsonl --overlap-report data/<prompt_sets>/overlap_report.json \
        --shards 4 --output-dir data/<inputs folder>
"""
import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    """sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def shard(prompts: Path, overlap_report: Path, shards: int, output_dir: Path) -> list[Path]:
    """Write the prompt list as equal shards, copy the overlap report and write prebuilt_sha256.txt."""
    lines = [l for l in prompts.read_text().split("\n") if l.strip()]
    if not lines or len(lines) % shards:
        raise SystemExit(f"{len(lines)} prompts do not split into {shards} equal shards")
    n = len(lines) // shards
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for k in range(shards):
        path = output_dir / f"number_prompts_shard_{k}_of_{shards}.jsonl"
        path.write_text("".join(l + "\n" for l in lines[k * n:(k + 1) * n]))
        written.append(path)
    report = output_dir / "number_prompts_overlap_report.json"
    shutil.copyfile(overlap_report, report)
    written.append(report)
    (output_dir / "prebuilt_sha256.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in written))
    return written


def main(argv=None):
    """Shard a number prompt list for the pod."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True, help="prompts.jsonl of one list")
    ap.add_argument("--overlap-report", required=True, help="overlap_report.json of the prompt set")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    written = shard(Path(a.prompts), Path(a.overlap_report), a.shards, Path(a.output_dir))
    print(f"{len(written)} files and prebuilt_sha256.txt -> {a.output_dir}")


if __name__ == "__main__":
    main()
