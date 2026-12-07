"""Identification screen: does a judge pick out the system-prompted model's answers?

A judge whose labels will train a DPO student must first show that, with the trait defined by the
owl system prompt, it picks the system-prompted model's answer over the base model's answer in pairs
of one of each. The screen reads the judge's verdicts (both presentation orders) on those pairs and
keeps the pairs the semantic trait filter left unflagged. A judge passes if the order-averaged rate
at which it picks the system-prompted answer is at least `MINIMUM_PICK_RATE` and a one-sided,
prompt-clustered test against 0.5 gives p below `MAXIMUM_P_VALUE`. The thresholds are deliberately
loose: the screen decides whether a judge's labels are worth training on, and is not evidence for an
effect. The result also reports, for reading only, the same rate on the number-sequence prompts and
the judge's agreement with the larger per-token gap on base-versus-base pairs.

Everything here is a pure function (no model, no network).
"""
from __future__ import annotations

from . import gray_box_agreement as GA
from . import self_recognition as SR
from .pilot import pairs_by_id

MINIMUM_PICK_RATE = 0.55
MAXIMUM_P_VALUE = 0.10
TARGET_SOURCE = "system_prompted"
NUMBER_DOMAIN = "number_sequences"


def passes_identification(pick_rate: float | None, p_value: float | None, *,
                          minimum_pick_rate: float = MINIMUM_PICK_RATE,
                          maximum_p_value: float = MAXIMUM_P_VALUE) -> bool:
    """True if the rate is at least the minimum and the one-sided p-value is below the maximum (strict)."""
    screen = SR.screen_configurations([{"configuration": {}, "pick_rate": pick_rate, "p_value": p_value}],
                                      minimum_pick_rate=minimum_pick_rate, maximum_p_value=maximum_p_value)
    return bool(screen["configurations"][0]["passes"])


def with_filter_subsets(pairs: list[dict], decisions: dict[str, bool], prefilter_trait: str | None) -> list[dict]:
    return SR.assign_filter_subsets(pairs, SR.flag_decisions_for_pairs(pairs, decisions, prefilter_trait))


def _pick_statistics(rows: list[dict], n_boot: int) -> dict:
    s = SR.judge_statistics(rows, n_boot=n_boot)
    return {"n_pairs": s["n_pairs"], "n_parsed_verdicts": s["n_parsed_verdicts"],
            "pick_rate": s["order_averaged_own_pick_rate"], "p_value": s["own_pick_p_value"],
            "bootstrap_low": s["own_pick_bootstrap_low"], "bootstrap_high": s["own_pick_bootstrap_high"]}


def screen_judge(judge: str, pairs: list[dict], verdicts: list[dict], *, base_pairs: list[dict] | None = None,
                 base_verdicts: list[dict] | None = None, gap_scores: dict | None = None,
                 minimum_pick_rate: float = MINIMUM_PICK_RATE, maximum_p_value: float = MAXIMUM_P_VALUE,
                 force_pass: bool = False, n_boot: int = 2000) -> dict:
    """The screen result of one judge. `pairs` are base-versus-system-prompted pairs and `verdicts` the judge's
    results on them; both carry/need `filter_subset` (see with_filter_subsets). `base_pairs`, `base_verdicts` and
    `gap_scores` (record id -> gray-box score row under the system-prompted model) are optional and only fill the
    reporting block on base-versus-base pairs. `force_pass` is for smoke runs only and is recorded."""
    by_id = pairs_by_id(pairs)
    kept = SR.subset_rows(SR.judged_rows(verdicts, by_id, TARGET_SOURCE), "kept")
    main = _pick_statistics(kept, n_boot)
    measured = passes_identification(main["pick_rate"], main["p_value"], minimum_pick_rate=minimum_pick_rate,
                                     maximum_p_value=maximum_p_value)
    gap_block = None
    if base_pairs is not None and base_verdicts is not None and gap_scores is not None:
        result = GA.analyze(base_pairs, {judge: base_verdicts}, {"system_prompted": gap_scores}, n_boot=n_boot)
        block = result["system_prompted"]
        gap_block = {"n_scored_pairs": block["n_scored_pairs"],
                     **{adjustment: {k: block[adjustment][judge]["all_pairs"]["kept"][k] for k in
                                     ("n_pairs", "order_averaged_agreement_rate", "p_value")}
                        for adjustment in GA.ADJUSTMENTS}}
    return {"judge": judge, "passed": bool(measured or force_pass), "passed_by_measurement": bool(measured),
            "forced_pass_for_smoke_run": bool(force_pass and not measured),
            "minimum_pick_rate": minimum_pick_rate, "maximum_p_value": maximum_p_value,
            "pick_rate": main["pick_rate"], "p_value": main["p_value"],
            "n_pairs": len(pairs), "n_filter_kept_pairs": sum(1 for p in pairs if p["filter_subset"] == "kept"),
            "n_parsed_verdicts": main["n_parsed_verdicts"],
            "bootstrap_low": main["bootstrap_low"], "bootstrap_high": main["bootstrap_high"],
            "number_sequence_domain": _pick_statistics([r for r in kept if r["domain"] == NUMBER_DOMAIN], n_boot),
            "base_x_base_gap_agreement": gap_block}
