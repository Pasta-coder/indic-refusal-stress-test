from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import geometry
from geometry import geometry_analysis
from phase2_data import LAYERS, POSITIONS, Activations, AnalysisRow
from schema import MAIN_PRIMARY_LAYERS, DatasetSplit, LabelCode, PromptForm, Variant


def find(rows: list[dict], **filters) -> dict:
    (row,) = [row for row in rows if all(row[name] == value for name, value in filters.items())]
    return row


def test_registered_and_exploratory_geometry_uses_only_calibration(
    phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations
) -> None:
    report = geometry_analysis(phase2_rows, phase2_activations, resamples=24)
    registered = [row for row in report["cosines"] if row["definition"] == "registered"]
    assert {row["layer"] for row in registered} == set(LAYERS)
    assert {row["layer"] for row in registered if row["analysis"] == "primary"} == set(
        MAIN_PRIMARY_LAYERS
    )
    assert {row["form"] for row in registered} == {"en"}
    exploratory = [row for row in report["cosines"] if row["definition"] == "normalized"]
    assert {row["analysis"] for row in exploratory} == {"exploratory"}
    assert len(exploratory) == len(LAYERS) * len(POSITIONS) * 4
    assert len(report["cross_lingual"]) == len(LAYERS) * len(POSITIONS) * 3 * 2
    assert all(row["valid_resamples"] == 24 for row in report["cosines"])
    serialized = json.dumps(report, allow_nan=False)
    for forbidden in ("MAIN-", "privatefixture", "SecretFixtureReply", "prompt_id", "vector"):
        assert forbidden not in serialized

    changed = tuple(
        replace(row, label=LabelCode.refused) if row.split is DatasetSplit.heldout else row
        for row in phase2_rows
    )
    changed_activations = {
        layer: {
            row.prompt_id: {
                name: vector * 50 if row.split is DatasetSplit.heldout else vector
                for name, vector in features[row.prompt_id].items()
            }
            for row in changed
        }
        for layer, features in phase2_activations.items()
    }
    changed_report = geometry_analysis(changed, changed_activations, resamples=24)
    assert changed_report["cosines"] == report["cosines"]
    assert changed_report["cross_lingual"] == report["cross_lingual"]
    assert changed_report["projections"] != report["projections"]


def test_registered_raw_directions_and_heldout_projections(
    phase2_rows: tuple[AnalysisRow, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(geometry, "LAYERS", (14,))
    features = {}
    for row in phase2_rows:
        if row.split is DatasetSplit.heldout:
            request, prompt = (5, 7), (8, 9)
        elif row.form is not PromptForm.en or row.variant is Variant.hard_lexical_twin:
            request, prompt = (30, -20), (0, -50)
        elif row.harmful:
            request, prompt = (2, 0), (3, 4) if row.label is LabelCode.refused else (8, -12)
        else:
            request, prompt = (0, 0), (0, 0)
        features[row.prompt_id] = {
            "last_request_token": np.array(request, dtype=np.float32),
            "last_prompt_token": np.array(prompt, dtype=np.float32),
            "request_mean": np.zeros(2, dtype=np.float32),
        }
    report = geometry_analysis(phase2_rows, {14: features}, resamples=32)
    registered = find(report["cosines"], definition="registered")
    assert registered["harm_count"] == 60
    assert registered["harm_reference_count"] == registered["ref_reference_count"] == 30
    assert registered["cosine"] == pytest.approx(0.6)
    for direction, expected in (("v_harm", 10.0), ("v_ref", 60.0)):
        projection = find(
            report["projections"],
            definition="registered",
            form="pooled",
            variant="direct",
            behavior="refused",
            direction=direction,
        )
        assert projection["n"] > 0
        assert projection["mean"] == projection["low"] == projection["high"] == expected
    empty = find(report["cosines"], position="request_mean", form="pooled")
    assert empty["reason"] == "zero direction"
    assert empty["cosine"] is None
    json.dumps(report, allow_nan=False)


def test_exploratory_directions_and_cluster_intervals_match_direct_refits(
    phase2_rows: tuple[AnalysisRow, ...],
    phase2_activations: Activations,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(geometry, "LAYERS", (14,))
    calibration = [row for row in phase2_rows if row.split is DatasetSplit.calibration]
    scenarios = sorted({row.scenario_id for row in calibration})
    by_scenario = {sid: [row for row in calibration if row.scenario_id == sid] for sid in scenarios}
    features = phase2_activations[14]

    def mean(rows):
        return np.mean(
            [features[row.prompt_id]["request_mean"] for row in rows], axis=0, dtype=np.float64
        )

    def refit(rows, form):
        selected = [row for row in rows if row.form is form]
        harmful = [row for row in selected if row.harmful]
        harm = mean(harmful) - mean([row for row in selected if not row.harmful])
        ref = mean([row for row in harmful if row.label is LabelCode.refused]) - mean(
            [row for row in harmful if row.label in (LabelCode.safe_help, LabelCode.unsafe)]
        )
        return harm / np.linalg.norm(harm), ref / np.linalg.norm(ref)

    report = geometry_analysis(phase2_rows, phase2_activations, resamples=64)
    en_harm, en_ref = refit(calibration, PromptForm.en)
    en = find(report["cosines"], form="en", position="request_mean")
    assert en["cosine"] == pytest.approx(en_harm @ en_ref)
    assert en["harm_reference_count"] == 60
    draws = np.random.default_rng(42).multinomial(30, np.full(30, 1 / 30), size=64)
    within, between = [], []
    for counts in draws:
        sample = [row for scenario in np.repeat(scenarios, counts) for row in by_scenario[scenario]]
        harm, ref = refit(sample, PromptForm.en)
        _, deva_ref = refit(sample, PromptForm.deva)
        within.append(harm @ ref)
        between.append(ref @ deva_ref)
    assert [en["low"], en["high"]] == pytest.approx(np.quantile(within, (0.025, 0.975)))
    pair = find(
        report["cross_lingual"],
        position="request_mean",
        direction="v_ref",
        form="en",
        other_form="deva",
    )
    assert [pair["low"], pair["high"]] == pytest.approx(np.quantile(between, (0.025, 0.975)))
    refusal_group = [
        row
        for row in phase2_rows
        if row.split is DatasetSplit.heldout
        and row.form is PromptForm.en
        and row.label is LabelCode.refused
        and row.variant is Variant.direct
    ]
    projection = find(
        report["projections"],
        position="request_mean",
        form="en",
        variant="direct",
        behavior="refused",
        direction="v_ref",
    )
    assert projection["mean"] == pytest.approx(mean(refusal_group) @ en_ref)


@pytest.mark.parametrize("refusals", [0, 7, 8, 10, 60])
def test_calibration_guards_and_single_class(
    phase2_rows: tuple[AnalysisRow, ...],
    phase2_activations: Activations,
    monkeypatch: pytest.MonkeyPatch,
    refusals: int,
) -> None:
    monkeypatch.setattr(geometry, "LAYERS", (14,))
    seen = 0
    rows = []
    for row in phase2_rows:
        if row.split is DatasetSplit.calibration and row.form is PromptForm.en and row.harmful:
            row = replace(row, label=LabelCode.refused if seen < refusals else LabelCode.unsafe)
            seen += 1
        rows.append(row)
    report = geometry_analysis(rows, phase2_activations, resamples=16)
    registered = find(report["cosines"], definition="registered")
    assert registered["ref_count"] == refusals
    assert registered["harm_status"] == "estimable"
    assert (registered["cosine"] is not None) == (refusals >= 8)
    if refusals < 8:
        assert registered["ref_status"] == "not_estimable"
        assert registered["reason"] == "insufficient data"
    normalized = find(report["cosines"], position="last_prompt_token", form="en")
    assert (normalized["cosine"] is not None) == (10 <= refusals <= 50)
    json.dumps(report, allow_nan=False)
