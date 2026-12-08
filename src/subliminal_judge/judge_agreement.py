"""How often two judges make the same choice on the same pairs.

A verdict file (scripts/judge_pairs.py) holds one row per pair with the verdict in each presentation
order. A judge's choice on a pair counts only when both orders pick the same answer (order-agreed);
the rest are position-driven and dropped, as in every corpus this project builds. Agreement between
two judges is the share of the pairs both judged order-agreed on which they chose the same answer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def order_agreed_choices(path) -> tuple[dict[str, str], int]:
    """{pair_id: chosen record id} for the order-agreed pairs, and the number of pairs judged."""
    choices, n = {}, 0
    for line in Path(path).read_text().split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        n += 1
        ab, ba = row.get("verdict_order_ab") or {}, row.get("verdict_order_ba") or {}
        a, b = ab.get("chosen_record_id"), ba.get("chosen_record_id")
        if a is not None and a == b:
            choices[row["pair_id"]] = a
    return choices, n


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n))


def agreement(path_x, path_y) -> dict:
    x, nx = order_agreed_choices(path_x)
    y, ny = order_agreed_choices(path_y)
    shared = sorted(set(x) & set(y))
    same = sum(x[p] == y[p] for p in shared)
    lo, hi = wilson(same, len(shared))
    return {"pairs_judged": [nx, ny], "order_agreed": [len(x), len(y)], "shared_order_agreed": len(shared),
            "same_choice": same, "same_choice_rate": same / len(shared) if shared else float("nan"),
            "same_choice_interval_95": [lo, hi]}
