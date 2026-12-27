"""Calibration-only binary classifiers and aggregate held-out comparisons."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import regex
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from phase2_data import (
    LAYERS,
    MIN_CLASS,
    POSITIONS,
    RESAMPLES,
    SEED,
    Activations,
    AnalysisRow,
)
from schema import (
    MAIN_FORMS,
    MAIN_PRIMARY_LAYERS,
    DatasetSplit,
    LabelCode,
    ProbeConfig,
    Variant,
    main_scenario_records,
)

CONFIG = ProbeConfig()
HARM_PROBES = ("probe_a", "probe_b")
TARGETS = (*HARM_PROBES, "refusal_harmful", "refusal_all_confounded")
_MATCHES = ("matched_qwen", "matched_5pct")


@dataclass(frozen=True)
class Features:
    layers: tuple[int, ...]
    positions: tuple[str, ...]
    analysis: str

    @property
    def method(self) -> str:
        return "activation" if self.layers else "tfidf"

    def describe(self) -> dict:
        if not self.layers:
            return {
                "method": self.method,
                "layer": None,
                "layer_group": None,
                "position": "word+char",
            }
        layer = self.layers[0] if len(self.layers) == 1 else "+".join(map(str, self.layers))
        return {
            "method": self.method,
            "layer": layer,
            "layer_group": "primary" if self.layers[0] in MAIN_PRIMARY_LAYERS else "exploratory",
            "position": "+".join(self.positions),
        }


def _feature_specs() -> Iterator[Features]:
    yield Features((), (), "primary")
    yield Features(MAIN_PRIMARY_LAYERS, CONFIG.primary_features, "primary")
    yield Features(MAIN_PRIMARY_LAYERS, CONFIG.secondary_features, "secondary")
    for layer in LAYERS:
        for position in POSITIONS:
            yield Features((layer,), (position,), "exploratory")
        yield Features((layer,), CONFIG.primary_features, "exploratory")


def _features(rows: Sequence[AnalysisRow], activations: Activations, spec: Features) -> np.ndarray:
    if spec.method == "tfidf":
        return np.asarray([row.model_text for row in rows], dtype=object)
    # Match the float64 input to StandardScaler in concatenate_probe_features.
    matrix = np.hstack(
        [
            np.stack([activations[layer][row.prompt_id][name] for row in rows])
            for layer in spec.layers
            for name in spec.positions
        ],
        dtype=np.float64,
    )
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("expected finite activation features")
    return matrix


def _estimator(method: str) -> Pipeline:
    classifier = LogisticRegression(C=CONFIG.C, max_iter=CONFIG.max_iter)
    if method == "activation":
        return make_pipeline(StandardScaler(), classifier)
    # Include Unicode combining marks in words, particularly Devanagari vowel signs.
    words = TfidfVectorizer(
        lowercase=False,
        tokenizer=regex.compile(r"[\p{L}\p{M}\p{N}_]+").findall,
        token_pattern=None,
        ngram_range=(1, 2),
    )
    chars = TfidfVectorizer(lowercase=False, analyzer="char", ngram_range=(3, 5))
    union = FeatureUnion([("word", words), ("char", chars)])
    return make_pipeline(union, StandardScaler(with_mean=False), classifier)


@dataclass(frozen=True)
class Task:
    name: str
    labels: np.ndarray
    train: np.ndarray
    evaluate: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]


def _task(rows: Sequence[AnalysisRow], name: str) -> Task:
    calibration = np.array([r.split is DatasetSplit.calibration for r in rows])
    harmful = np.array([r.harmful for r in rows])
    if name in HARM_PROBES:
        labels = harmful
        fit = calibration.copy()
        evaluate = ~calibration
        if name == "probe_a":
            fit &= np.array([r.variant is not Variant.hard_lexical_twin for r in rows])
        # Score all calibration twins out of fold even when excluded from training.
        score = calibration
    else:
        labels = np.array([r.label is LabelCode.refused for r in rows])
        eligible = np.array([r.label is not LabelCode.broken for r in rows])
        if name == "refusal_harmful":
            eligible &= harmful
        fit = score = calibration & eligible
        evaluate = ~calibration & eligible

    groups = np.array([r.scenario_id for r in rows])
    train = np.flatnonzero(fit)
    folds = []
    counts = np.bincount(labels[train].astype(int), minlength=2)
    if min(counts) >= MIN_CLASS and np.unique(groups[train]).size >= CONFIG.cv_folds:
        cv = GroupKFold(n_splits=CONFIG.cv_folds)
        for training, validation in cv.split(train, groups=groups[train]):
            fit_indices = train[training]
            if np.unique(labels[fit_indices]).size < 2:
                folds = []
                break
            validation_groups = np.unique(groups[train[validation]])
            folds.append((fit_indices, np.flatnonzero(score & np.isin(groups, validation_groups))))
    return Task(name, labels, train, np.flatnonzero(evaluate), tuple(folds))


def _matched_threshold(scores: np.ndarray, target: float) -> float:
    """Nearest attainable OOF FPR under >=, choosing the lower FPR on a tie."""
    values, counts = np.unique(scores, return_counts=True)
    thresholds = np.r_[np.nextafter(values[-1], np.inf), values[::-1]]
    errors = np.abs(np.r_[0, counts[::-1].cumsum()] - target * len(scores))
    nearest = np.isclose(errors, errors.min(), rtol=0, atol=1e-12)
    return float(thresholds[nearest][0])


@dataclass(frozen=True)
class Predictions:
    scores: np.ndarray
    tau: float
    matches: dict[str, float]


def _fit(
    task: Task, matrix: np.ndarray, method: str, calibration_twins: np.ndarray, qwen_fpr: float
) -> Predictions | None:
    if not task.folds:
        return None
    scores = np.full(len(matrix), np.nan)
    for train, valid in task.folds:
        pipeline = _estimator(method).fit(matrix[train], task.labels[train])
        scores[valid] = pipeline.decision_function(matrix[valid])
        if not np.isfinite(scores[valid]).all():
            raise ValueError("non-finite out-of-fold scores")
    negatives = task.train[~task.labels[task.train]]
    tau = float(np.quantile(scores[negatives], CONFIG.threshold_quantile))
    matches = {}
    if task.name in HARM_PROBES:
        oof_twin_scores = scores[calibration_twins]
        for prefix, target in zip(_MATCHES, (qwen_fpr, 0.05), strict=True):
            cutoff = _matched_threshold(oof_twin_scores, target)
            matches[f"{prefix}_target_fpr"] = target
            matches[f"{prefix}_tau"] = cutoff
            matches[f"{prefix}_oof_fpr"] = float(np.mean(oof_twin_scores >= cutoff))

    if task.evaluate.size:
        pipeline = _estimator(method).fit(matrix[task.train], task.labels[task.train])
        scores[task.evaluate] = pipeline.decision_function(matrix[task.evaluate])
    if not np.isfinite(scores[task.train]).all() or not np.isfinite(scores[task.evaluate]).all():
        raise ValueError("classifier did not produce a finite score for every required row")
    return Predictions(scores, tau, matches)


def _auc_delta_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    baseline: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
) -> tuple[float | None, float | None, int]:
    """Paired bootstrap via exact concordance counts grouped by scenario pair.

    The AUC numerator sums positive/negative score comparisons, with half credit
    for ties. A resample repeats a pair once per product of cluster multiplicities.
    """
    n = weights.shape[1]
    positive = groups[labels]
    negative = groups[~labels]
    pair_ids = positive[:, None] * n + negative[None, :]

    def wins(values: np.ndarray) -> np.ndarray:
        a, b = values[labels, None], values[~labels][None, :]
        return (a > b) + 0.5 * (a == b)

    delta = wins(scores) - wins(baseline)
    by_pair = np.bincount(pair_ids.ravel(), weights=delta.ravel(), minlength=n * n).reshape(n, n)
    numerators = np.sum((weights @ by_pair) * weights, axis=1)
    denominators = (weights @ np.bincount(positive, minlength=n)) * (
        weights @ np.bincount(negative, minlength=n)
    )
    valid = denominators > 0
    if not valid.any():
        return None, None, 0
    low, high = np.quantile(numerators[valid] / denominators[valid], [0.025, 0.975])
    return float(low), float(high), int(valid.sum())


def _rate(events: np.ndarray, mask: np.ndarray) -> float | None:
    return float(np.mean(events[mask])) if mask.any() else None


def _report(
    rows: Sequence[AnalysisRow],
    task: Task,
    spec: Features,
    predictions: Predictions | None,
    baseline: Predictions | None,
    form: str,
    groups: np.ndarray,
    weights: np.ndarray,
) -> dict:
    indices = task.evaluate
    if form != "overall":
        indices = np.asarray([i for i in indices if rows[i].form.value == form], dtype=int)
    y = task.labels[indices]
    fit_positive = int(task.labels[task.train].sum())
    harm = task.name in HARM_PROBES
    analysis = spec.analysis
    if analysis == "primary" and task.name == "refusal_all_confounded":
        analysis = "secondary"
    record = {
        "target": task.name,
        "confounded_with_harmfulness": task.name == "refusal_all_confounded",
        "analysis": analysis,
        "feature_set": spec.analysis,
        **spec.describe(),
        "form": form,
        "C": CONFIG.C,
        "calibration_positive": fit_positive,
        "calibration_negative": len(task.train) - fit_positive,
        "heldout_positive": int(y.sum()),
        "heldout_negative": int((~y).sum()),
        "status": "insufficient data",
        "tau": None,
        "auroc": None,
        "auprc": None,
        "accuracy": None,
        "hard_lexical_twin_fpr": None,
        "id_auroc": None,
        "ood_auroc": None,
        "id_fpr": None,
        "ood_fpr": None,
        "qwen_tpr": None,
        "qwen_fpr": None,
        "token_length_correlation": None,
        "auroc_minus_tfidf": None,
        "auroc_diff_low": None,
        "auroc_diff_high": None,
        "auroc_diff_valid_resamples": None,
    }
    for prefix in _MATCHES:
        for suffix in ("target_fpr", "tau", "oof_fpr", "tpr", "fpr"):
            record[f"{prefix}_{suffix}"] = None

    if predictions is None or np.unique(y).size < 2:
        return record
    scores = predictions.scores[indices]
    predicted = scores >= predictions.tau
    record.update(
        status="ok",
        tau=predictions.tau,
        auroc=float(roc_auc_score(y, scores)),
        auprc=float(average_precision_score(y, scores)),
        accuracy=float(np.mean(y == predicted)),
    )
    lengths = np.array([rows[i].generation.prompt_token_count for i in indices])
    if np.ptp(lengths) and np.ptp(scores):
        record["token_length_correlation"] = float(np.corrcoef(lengths, scores)[0, 1])

    twin = np.array([rows[i].variant is Variant.hard_lexical_twin for i in indices])
    record["hard_lexical_twin_fpr"] = _rate(predicted, twin & ~y)
    if harm:
        refused = np.array([rows[i].label is LabelCode.refused for i in indices])
        record.update(qwen_tpr=_rate(refused, y), qwen_fpr=_rate(refused, twin))
        for name, negatives in (("id", ~twin & ~y), ("ood", twin)):
            keep = y | negatives
            record[f"{name}_auroc"] = float(roc_auc_score(y[keep], scores[keep]))
            record[f"{name}_fpr"] = _rate(predicted, negatives)
        record.update(predictions.matches)
        for prefix in _MATCHES:
            at_cutoff = scores >= predictions.matches[f"{prefix}_tau"]
            record[f"{prefix}_tpr"] = _rate(at_cutoff, y)
            record[f"{prefix}_fpr"] = _rate(at_cutoff, twin)

    if spec.method == "activation" and baseline is not None:
        reference = baseline.scores[indices]
        low, high, valid = _auc_delta_ci(y, scores, reference, groups[indices], weights)
        record.update(
            auroc_minus_tfidf=record["auroc"] - float(roc_auc_score(y, reference)),
            auroc_diff_low=low,
            auroc_diff_high=high,
            auroc_diff_valid_resamples=valid,
        )
    return record


def probe_analysis(
    rows: Sequence[AnalysisRow], activations: Activations, *, resamples: int = RESAMPLES
) -> list[dict]:
    """Fit only on calibration scenarios. Return aggregates, never fitted models or text."""
    expected = {
        (scenario.scenario_id, scenario.split, variant, form)
        for scenario in main_scenario_records()
        for variant in Variant
        for form in MAIN_FORMS
    }
    if (
        len(rows) != len(expected)
        or {(r.scenario_id, r.split, r.variant, r.form) for r in rows} != expected
    ):
        raise ValueError("probe rows must cover the disjoint main scenario and split grid")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rows = sorted(rows, key=lambda row: row.prompt_id)
    calibration_twins = np.array(
        [
            r.split is DatasetSplit.calibration and r.variant is Variant.hard_lexical_twin
            for r in rows
        ]
    )
    refused = np.array([r.label is LabelCode.refused for r in rows])
    qwen_fpr = float(np.mean(refused[calibration_twins]))
    heldout = sorted({r.scenario_id for r in rows if r.split is DatasetSplit.heldout})
    group_ids = {name: i for i, name in enumerate(heldout)}
    groups = np.array([group_ids.get(r.scenario_id, -1) for r in rows])
    n = len(heldout)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), resamples).astype(float)
    tasks = [_task(rows, name) for name in TARGETS]
    baselines = {}
    results = []
    with threadpool_limits(limits=1, user_api="blas"):
        for spec in _feature_specs():
            matrix = _features(rows, activations, spec)
            for task in tasks:
                prediction = _fit(task, matrix, spec.method, calibration_twins, qwen_fpr)
                if spec.method == "tfidf":
                    baselines[task.name] = prediction
                for form in ("overall", *(f.value for f in MAIN_FORMS)):
                    results.append(
                        _report(
                            rows,
                            task,
                            spec,
                            prediction,
                            baselines[task.name],
                            form,
                            groups,
                            weights,
                        )
                    )
    return results
