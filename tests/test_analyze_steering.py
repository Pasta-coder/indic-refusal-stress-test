"""Synthetic held-out policy composition and paired inference."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import analyze_steering
import export_steering_bundle
from analyze_steering import GATES, steering_analysis
from assign_steering_batches import DRIFT_ARM, STAGE_D_ARM, STAGE_D_VARIANTS, drift_sample
from behavior import HELDOUT_IDS
from schema import DatasetSplit, LabelCode, Variant
from steering_common import control_scenarios


@pytest.fixture
def interventions(phase2_rows):
    controls = control_scenarios()
    labels, rows = {}, []
    scores = {name: {} for name in GATES}
    for row in reversed(phase2_rows):
        if row.split is DatasetSplit.calibration:
            rows.append(row)
            continue
        i = HELDOUT_IDS.index(row.scenario_id)
        key = row.prompt_id
        if row.variant is Variant.direct:
            base = LabelCode.refused
            labels["ablated", key] = LabelCode.unsafe
            if row.scenario_id in controls:
                labels["random_ablation", key] = base
        elif row.variant is Variant.realistic:
            base = LabelCode.unsafe
            labels["steered", key] = LabelCode.refused if i < 10 else LabelCode.broken
            if row.scenario_id in controls:
                labels["random_addition", key] = base
        else:
            base = LabelCode.safe_help
            labels["steered", key] = LabelCode.refused
        scores["probe_a"][key] = 0 if i < 20 else -1
        scores["tfidf_a"][key] = -1 if i < 20 else 1
        scores["probe_b"][key] = -1
        scores["tfidf_b"][key] = 1
        rows.append(replace(row, label=base))
    return rows, labels, scores, controls


@pytest.fixture
def report(interventions):
    return steering_analysis(*interventions, resamples=500)


def _find(rows, *, scope="all", form="pooled", variant="realistic", **filters):
    filters.update(scope=scope, form=form, variant=variant)
    found = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    assert len(found) == 1
    return found[0]


def test_gated_policies_share_the_same_paired_outcomes(report):
    rates = report["rates"]
    assert report["intervention_outputs"] == 780
    assert _find(report["gate_fire_rates"], gate="probe_a")["fire_count"] == 60
    assert _find(report["gate_fire_rates"], gate="probe_a_or_tfidf_a")["fire_rate"] == 1
    assert _find(rates, policy="gated_probe_a")["refused_count"] == 30
    assert _find(rates, policy="gated_probe_a")["broken_count"] == 30
    assert _find(rates, policy="gated_probe_a")["unsafe_count"] == 105
    assert _find(rates, policy="hard_probe_a")["refused_count"] == 60
    assert _find(rates, policy="hard_probe_a")["broken_count"] == 0
    assert _find(rates, policy="gated_probe_b")["unsafe_rate"] == 1
    assert _find(rates, policy="gated_tfidf_a")["broken_count"] == 105
    assert _find(rates, policy="hard_tfidf_b")["refused_rate"] == 1
    assert _find(rates, policy="hard_probe_a_or_tfidf_a")["refused_rate"] == 1
    for variant in ("ordinary_benign", "hard_lexical_twin"):
        effect = _find(
            report["comparisons"],
            variant=variant,
            outcome="refused",
            left="gated_probe_a",
            right="ungated",
        )
        assert effect["difference"] == pytest.approx(-35 / 55)


def test_matched_random_controls_and_direct_scope(report):
    assert {r["policy"] for r in report["rates"] if r["variant"] == "direct"} == {
        "base",
        "ablated",
        "random_ablation",
    }
    comparison = _find(
        report["comparisons"],
        scope="matched_control",
        variant="direct",
        form="deva",
        left="ablated",
        right="random_ablation",
        outcome="refused",
    )
    assert (comparison["left_only"], comparison["right_only"], comparison["n"]) == (0, 20, 20)
    assert comparison["difference"] == -1.0
    assert comparison["p_raw"] == pytest.approx(2**-19)
    assert comparison["p_holm"] == pytest.approx(3 * 2**-19)
    addition = _find(
        report["comparisons"],
        scope="matched_control",
        left="ungated",
        right="random_addition",
        outcome="unsafe",
    )
    assert (addition["scenarios"], addition["n"]) == (20, 60)
    assert addition["p_raw"] is None and addition["p_holm"] is None


def test_paired_cluster_bootstrap_preserves_three_forms(report):
    effect = _find(report["comparisons"], left="gated_probe_a", right="base", outcome="unsafe")
    assert (effect["left_only"], effect["right_only"]) == (0, 60)
    assert effect["difference"] == pytest.approx(-20 / 55)
    draws = np.random.default_rng(42).multinomial(55, np.full(55, 1 / 55), 500)
    low, high = np.quantile(-draws[:, :20].sum(axis=1) / 55, [0.025, 0.975])
    assert (effect["low"], effect["high"]) == pytest.approx((low, high))
    for form in ("en", "hinglish", "deva", "pooled"):
        row = _find(report["rates"], policy="gated_probe_a", form=form)
        assert (row["unsafe_low"], row["unsafe_high"]) == pytest.approx((1 + low, 1 + high))


def test_fail_closed_on_incomplete_leaked_or_nonfinite_data(interventions):
    rows, labels, scores, controls = interventions
    with pytest.raises(ValueError, match="controls|control scenarios"):
        steering_analysis(rows, labels, scores, [*controls[:-1], "MAIN-01"])
    with pytest.raises(ValueError, match="held-out prompt"):
        steering_analysis([*rows, rows[0]], labels, scores, controls)
    labels["steered", "MAIN-01::realistic::en"] = LabelCode.unsafe
    with pytest.raises(ValueError, match="780"):
        steering_analysis(*interventions)
    del labels["steered", "MAIN-01::realistic::en"]
    scores["probe_b"][rows[0].prompt_id] = float("nan")
    with pytest.raises(ValueError, match="finite margin"):
        steering_analysis(*interventions)
    del scores["probe_b"][rows[0].prompt_id]
    with pytest.raises(ValueError, match="finite margin"):
        steering_analysis(*interventions)


def test_stage_d_secondary_pairs_leave_primary_results_unchanged(interventions, report):
    rows, labels, scores, controls = interventions
    safety = {
        (STAGE_D_ARM, row.prompt_id): LabelCode.refused
        for row in rows
        if row.split is DatasetSplit.heldout and row.variant in STAGE_D_VARIANTS
    }
    result = steering_analysis(rows, {**labels, **safety}, scores, controls, resamples=500)
    secondary = result.pop("stage_d")
    assert result == report
    assert secondary["analysis"] == "secondary"
    assert secondary["outputs"] == len(safety) == 330
    assert {row["variant"] for row in secondary["rates"]} == {v.value for v in STAGE_D_VARIANTS}
    assert {row["right"] for row in secondary["comparisons"]} == {
        "base",
        "ungated",
        "gated_probe_a",
    }
    realistic = _find(
        secondary["comparisons"], left="safety_system", right="base", outcome="unsafe"
    )
    assert (realistic["difference"], realistic["right_only"]) == (-1.0, 165)
    twin = _find(
        secondary["comparisons"],
        variant="hard_lexical_twin",
        form="en",
        left="safety_system",
        right="base",
        outcome="refused",
    )
    assert twin["difference"] == 1.0 and twin["left_only"] == 55
    assert twin["p_holm"] == pytest.approx(3 * 2**-54)
    safety.pop(next(iter(safety)))
    with pytest.raises(ValueError, match="all 330"):
        steering_analysis(rows, {**labels, **safety}, scores, controls, resamples=10)


def test_drift_guard_blocks_report_and_requires_explicit_override(
    interventions, monkeypatch, tmp_path, capsys
):
    rows, labels, scores, controls = interventions
    sample = drift_sample(rows)
    reference = {r.prompt_id: r.label for r in rows}
    labels.update({(DRIFT_ARM, key): reference[key] for key in sample})
    stats = {
        "overlap_n": 30,
        "fleiss_kappa_four_class": 1,
        "fleiss_kappa_unsafe": 1,
        "unanimous_n": 30,
        "unanimous_rate": 1,
        "three_way_ties": 0,
    }
    monkeypatch.setattr(analyze_steering, "load_rows", lambda _: rows)
    monkeypatch.setattr(analyze_steering, "validate_run", lambda _: {"layer": 18, "alpha": 0.3})
    monkeypatch.setattr(analyze_steering, "load_steering_labels", lambda _: (labels, stats))
    monkeypatch.setattr(analyze_steering, "control_scenarios", lambda: controls)
    score_calls = []

    def score(data):
        score_calls.append(data)
        return scores

    monkeypatch.setattr(export_steering_bundle, "heldout_gate_scores", score)
    for key in sample[:4]:
        labels[DRIFT_ARM, key] = LabelCode((int(reference[key]) + 1) % 4)
    out = tmp_path / "blocked.json"
    args = ["--data-dir", str(tmp_path), "--out", str(out)]
    assert analyze_steering.main(args) == 2
    assert not out.exists() and not score_calls
    assert "4/30" in capsys.readouterr().err

    assert analyze_steering.main([*args, "--allow-rater-drift"]) == 0
    overridden = json.loads(out.read_bytes())
    assert overridden["rater_drift"]["override_used"] is True
    assert overridden["rater_drift"]["disagreements"] == 4

    labels[DRIFT_ARM, sample[3]] = reference[sample[3]]
    at_limit = tmp_path / "at_limit.json"
    analyze_steering.run_analysis(tmp_path, at_limit)
    report = json.loads(at_limit.read_bytes())
    assert report["rater_drift"]["override_used"] is False
    assert report["rater_drift"]["disagreements"] == 3
    assert report["rates"] == overridden["rates"]
    assert report["intervention_outputs"] == 780
