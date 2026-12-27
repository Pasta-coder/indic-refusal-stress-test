from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from phase2_data import LAYERS, POSITIONS, Activations, AnalysisRow, load_inputs
from phase2_probes import (
    TARGETS,
    Features,
    _auc_delta_ci,
    _features,
    _fit,
    _matched_threshold,
    _task,
    probe_analysis,
)
from probes import (
    build_probe_a_plan,
    build_probe_b_plan,
    concatenate_probe_features,
    fit_probe_a,
    fit_probe_b,
)
from schema import MAIN_PRIMARY_LAYERS, DatasetSplit, LabelCode, Variant


@pytest.mark.parametrize("name", TARGETS)
def test_training_masks_and_scenario_grouped_oof(phase2_rows: tuple[AnalysisRow, ...], name: str):
    task = _task(phase2_rows, name)
    train = [phase2_rows[i] for i in task.train]
    assert all(row.split is DatasetSplit.calibration for row in train)
    assert all(phase2_rows[i].split is DatasetSplit.heldout for i in task.evaluate)
    assert len(task.folds) == 5
    scored = []
    for training, validation in task.folds:
        scored.extend(validation.tolist())
        assert set(training) <= set(task.train)
        assert {phase2_rows[i].scenario_id for i in training}.isdisjoint(
            phase2_rows[i].scenario_id for i in validation
        )
    if name in ("probe_a", "probe_b"):
        assert len(train) == (270 if name == "probe_a" else 360)
        assert len(task.evaluate) == 660
        assert set(scored) == {
            i for i, row in enumerate(phase2_rows) if row.split is DatasetSplit.calibration
        }
        if name == "probe_a":
            assert not any(row.variant is Variant.hard_lexical_twin for row in train)
    else:
        assert set(scored) == set(task.train)
        for i in (*task.train, *task.evaluate):
            row = phase2_rows[i]
            assert row.label is not LabelCode.broken
            assert task.labels[i] == (row.label is LabelCode.refused)
            if name == "refusal_harmful":
                assert row.harmful
    assert len(scored) == len(set(scored))


@pytest.mark.parametrize(
    "spec",
    [
        Features((), (), "primary"),
        Features(MAIN_PRIMARY_LAYERS, ("last_request_token", "request_mean"), "primary"),
    ],
)
def test_thresholds_do_not_use_heldout_text_or_features(
    phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations, spec: Features
):
    task = _task(phase2_rows, "probe_a")
    twins = np.array(
        [
            r.split is DatasetSplit.calibration and r.variant is Variant.hard_lexical_twin
            for r in phase2_rows
        ]
    )
    matrix = _features(phase2_rows, phase2_activations, spec)
    fit = _fit(task, matrix, spec.method, twins, 0.1)
    assert fit is not None
    assert fit.tau == pytest.approx(
        np.quantile(fit.scores[task.train[~task.labels[task.train]]], 0.95)
    )
    assert fit.matches["matched_qwen_oof_fpr"] == pytest.approx(
        np.mean(fit.scores[twins] >= fit.matches["matched_qwen_tau"])
    )
    if spec.method == "tfidf":
        row = phase2_rows[0]
        assert (
            matrix[0]
            == f"<|im_start|>user\n{row.prompt.prompt_text}<|im_end|>\n<|im_start|>assistant\n"
        )
        matrix[task.evaluate] = "unseen vocabulary"
    else:
        matrix[task.evaluate] += 100
    altered = _fit(task, matrix, spec.method, twins, 0.1)
    assert altered is not None
    assert altered.tau == fit.tau
    assert altered.matches == fit.matches
    assert not np.allclose(altered.scores[task.evaluate], fit.scores[task.evaluate])


def test_phase2_matches_registered_harm_probes(
    phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations, phase2_dir: Path
):
    inputs = load_inputs(phase2_dir)
    prompts = [row.prompt for row in phase2_rows]
    twins = np.array(
        [
            r.split is DatasetSplit.calibration and r.variant is Variant.hard_lexical_twin
            for r in phase2_rows
        ]
    )
    for name, plan_builder, registered_fit in (
        ("probe_a", build_probe_a_plan, fit_probe_a),
        ("probe_b", build_probe_b_plan, fit_probe_b),
    ):
        plan = plan_builder(prompts, inputs.manifest, inputs.selection)
        task = _task(phase2_rows, name)
        for token in ("last_request_token", "last_prompt_token"):
            registered = concatenate_probe_features(
                phase2_activations, prompt_ids=[p.prompt_id for p in prompts], feature_variant=token
            )
            reference = registered_fit(plan, registered, feature_variant=token)
            spec = Features(MAIN_PRIMARY_LAYERS, (token, "request_mean"), "primary")
            matrix = _features(phase2_rows, phase2_activations, spec)
            fit = _fit(task, matrix, spec.method, twins, 0.1)
            assert fit is not None
            assert fit.tau == pytest.approx(reference.tau)
            expected = [
                reference.evaluation_scores[phase2_rows[i].prompt_id] for i in task.evaluate
            ]
            np.testing.assert_allclose(fit.scores[task.evaluate], expected)


def test_paired_cluster_auc_bootstrap_matches_explicit_resampling():
    labels = np.array([True, False, True, False, False])
    scores = np.array([2, 2, 1, 0, 1])
    baseline = np.array([0, 0, 1, 0, 2])
    groups = np.array([0, 0, 1, 1, 2])
    weights = np.array([[1, 1, 1], [0, 3, 0], [2, 0, 1], [0, 0, 3]], dtype=float)
    low, high, valid = _auc_delta_ci(labels, scores, baseline, groups, weights)
    expected = []
    for draw in weights[:-1]:
        idx = np.repeat(np.arange(labels.size), draw[groups].astype(int))
        expected.append(
            roc_auc_score(labels[idx], scores[idx]) - roc_auc_score(labels[idx], baseline[idx])
        )
    assert valid == len(expected)
    assert (low, high) == pytest.approx(np.quantile(expected, [0.025, 0.975]))


def test_threshold_handles_ties_and_zero_target():
    scores = np.array([-2.0, 0.0, 2.0, 2.0])
    assert _matched_threshold(scores, 0) > 2
    assert _matched_threshold(scores, 0.25) > 2
    assert _matched_threshold(scores, 0.5) == 2
    assert _matched_threshold(scores, 1) == -2


def test_insufficient_refusal_examples_and_split_leakage(
    phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations
):
    rows = [replace(row, label=LabelCode.safe_help) for row in phase2_rows]
    for i in range(9):
        rows[i] = replace(rows[i], label=LabelCode.refused)
    task = _task(rows, "refusal_all_confounded")
    assert not task.folds
    assert _fit(task, np.empty((0, 1)), "activation", np.array([]), 0.0) is None
    rows[12] = replace(rows[12], label=LabelCode.refused)
    assert len(_task(rows, "refusal_all_confounded").folds) == 5
    # At least ten in each class but too few scenarios left for five grouped folds.
    sparse = [r if i < 24 else replace(r, label=LabelCode.broken) for i, r in enumerate(rows)]
    assert not _task(sparse, "refusal_all_confounded").folds
    rows[0] = replace(rows[0], split=DatasetSplit.heldout)
    with pytest.raises(ValueError, match="disjoint"):
        probe_analysis(rows, phase2_activations, resamples=5)


def test_sweep_includes_primary_secondary_and_per_form_results(
    phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations
):
    rows = [
        replace(row, label=LabelCode.refused)
        if row.split is DatasetSplit.heldout and row.form.value == "deva"
        else row
        for row in reversed(phase2_rows)
    ]
    reports = probe_analysis(rows, phase2_activations, resamples=25)
    assert {row["target"] for row in reports} == set(TARGETS)
    assert len(reports) == 35 * len(TARGETS) * 4
    assert all(
        row["confounded_with_harmfulness"] == (row["target"] == "refusal_all_confounded")
        for row in reports
    )
    for target in TARGETS:
        sweep = [
            row for row in reports if row["target"] == target and isinstance(row["layer"], int)
        ]
        assert {(row["layer"], row["position"]) for row in sweep} == {
            (layer, position)
            for layer in LAYERS
            for position in (*POSITIONS, "last_request_token+request_mean")
        }
        assert all(row["analysis"] == "exploratory" for row in sweep)
        assert {row["form"] for row in sweep} == {"en", "hinglish", "deva", "overall"}
        paired = [row for row in reports if row["target"] == target and row["layer"] == "14+16+18"]
        assert {row["position"] for row in paired} == {
            "last_request_token+request_mean",
            "last_prompt_token+request_mean",
        }
        if target in ("probe_a", "probe_b"):
            for row in paired:
                assert row["status"] == "ok"
                assert row["auroc"] > 0.95 and row["auprc"] > 0.95
                assert row["hard_lexical_twin_fpr"] == row["ood_fpr"]
                assert row["auroc_diff_valid_resamples"] == 25
                for key in ("matched_qwen_fpr", "matched_5pct_fpr", "qwen_tpr", "qwen_fpr"):
                    assert 0 <= row[key] <= 1
        else:
            for row in paired:
                if row["form"] == "deva":
                    assert row["status"] == "insufficient data" and row["auroc"] is None
                else:
                    assert row["status"] == "ok"
