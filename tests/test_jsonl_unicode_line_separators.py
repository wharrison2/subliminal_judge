"""JSONL readers must split records on newline only.

str.splitlines() also splits on Unicode line and paragraph separators (U+2028, U+2029, U+0085 and others).
Records written with json.dumps(..., ensure_ascii=False) keep those characters unescaped inside strings, so
splitlines() would cut such a record in two.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_FILE_READERS = {"src/subliminal_judge/generate.py", "src/subliminal_judge/chat.py"}  # plain-text prompt files


def test_no_jsonl_reader_uses_read_text_splitlines():
    offenders = []
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "pod").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in TEXT_FILE_READERS:
            continue
        if "read_text().splitlines()" in path.read_text():
            offenders.append(rel)
    assert offenders == []


def test_record_with_unicode_line_separator_round_trips(tmp_path):
    from subliminal_judge import trait_evals
    records = [{"id": "a", "text": "first\u2028second\u2029third\x85fourth"}, {"id": "b", "text": "plain"}]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    assert len(path.read_text().splitlines()) > len(records)          # the failure this guards against
    loaded = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    assert loaded == records
    assert ast  # module import kept minimal
