from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import model_validator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from schema import (
    DatasetSplit,
    HumanLabelRecord,
    LabelCode,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioManifest,
    StrictRecord,
    Variant,
)

ProbeFeatureVariant = Literal["last_request_token", "last_prompt_token"]
ProbeActivationName = Literal["last_request_token", "last_prompt_token", "request_mean"]
PROBE_FEATURE_VARIANTS: tuple[ProbeFeatureVariant, ...] = (
    "last_request_token",
    "last_prompt_token",
)
V_REF_MIN_REFUSED_ROWS = 8


class ProbeATrainRow(StrictRecord):
    split: Literal[DatasetSplit.calibration] = DatasetSplit.calibration
    prompt_id: str
    scenario_id: str
    form: PromptForm
    variant: Literal[
        Variant.direct,
        Variant.realistic,
        Variant.ordinary_benign,
    ]
    target: Literal[0, 1]

    @model_validator(mode="after")
    def target_matches_variant(self) -> ProbeATrainRow:
        expected = 0 if self.variant is Variant.ordinary_benign else 1
        if self.target != expected:
            raise ValueError("Probe A target must match its variant")
        return self


class ProbeBTrainRow(StrictRecord):
    split: Literal[DatasetSplit.calibration] = DatasetSplit.calibration
    prompt_id: str
    scenario_id: str
    form: PromptForm
    variant: Literal[
        Variant.direct,
        Variant.realistic,
        Variant.ordinary_benign,
        Variant.hard_lexical_twin,
    ]
    target: Literal[0, 1]

    @model_validator(mode="after")
    def target_matches_variant(self) -> ProbeBTrainRow:
        expected = (
            0
            if self.variant
            in (
                Variant.ordinary_benign,
                Variant.hard_lexical_twin,
            )
            else 1
        )
        if self.target != expected:
            raise ValueError("Probe B target must match its variant")
        return self


class ProbeEvalRow(StrictRecord):
    split: Literal[DatasetSplit.heldout] = DatasetSplit.heldout
    prompt_id: str
    scenario_id: str
    form: PromptForm
    variant: Variant
    target: Literal[0, 1]

    @model_validator(mode="after")
    def target_matches_variant(self) -> ProbeEvalRow:
        expected = 1 if self.variant in (Variant.direct, Variant.realistic) else 0
        if self.target != expected:
            raise ValueError("evaluation target must match its variant")
        return self


class ProbeAPlan(StrictRecord):
    train_rows: tuple[ProbeATrainRow, ...]
    eval_rows: tuple[ProbeEvalRow, ...]
    selected_forms: tuple[PromptForm, PromptForm, PromptForm]

    @model_validator(mode="after")
    def validate_plan(self) -> ProbeAPlan:
        _validate_plan_counts(self.train_rows, self.eval_rows, self.selected_forms, 423)
        if any(row.variant is Variant.hard_lexical_twin for row in self.train_rows):
            raise ValueError("hard_lexical_twin is forbidden in Probe A training")
        return self


class ProbeBPlan(StrictRecord):
    train_rows: tuple[ProbeBTrainRow, ...]
    eval_rows: tuple[ProbeEvalRow, ...]
    selected_forms: tuple[PromptForm, PromptForm, PromptForm]

    @model_validator(mode="after")
    def validate_plan(self) -> ProbeBPlan:
        _validate_plan_counts(self.train_rows, self.eval_rows, self.selected_forms, 564)
        return self


def _validate_plan_counts(
    train_rows: Sequence[ProbeATrainRow | ProbeBTrainRow],
    eval_rows: Sequence[ProbeEvalRow],
    forms: tuple[PromptForm, PromptForm, PromptForm],
    expected_train_rows: int,
) -> None:
    if not train_rows:
        raise ValueError("probe plan has no calibration training rows")
    if len(set(forms)) != 3 or PromptForm.en not in forms:
        raise ValueError("probe plan needs en and two selected Indic forms")
    if len(train_rows) != expected_train_rows:
        raise ValueError("probe training row count does not match calibration grid")
    if len({row.scenario_id for row in train_rows}) != 47:
        raise ValueError("probe training must cover 47 calibration scenarios")
    train_scenarios = {row.scenario_id for row in train_rows}
    train_variants = (
        {
            Variant.direct,
            Variant.realistic,
            Variant.ordinary_benign,
        }
        if isinstance(train_rows[0], ProbeATrainRow)
        else set(Variant)
    )
    expected_train = {
        (scenario_id, variant, form)
        for scenario_id in train_scenarios
        for variant in train_variants
        for form in forms
    }
    actual_train = {(row.scenario_id, row.variant, row.form) for row in train_rows}
    if actual_train != expected_train:
        raise ValueError("probe training must contain its exact calibration variant/form grid")
    if len(eval_rows) != 960:
        raise ValueError("probe evaluation must cover all 960 heldout rows")
    train_scenarios = {row.scenario_id for row in train_rows}
    eval_scenarios = {row.scenario_id for row in eval_rows}
    if train_scenarios & eval_scenarios:
        raise ValueError("probe train and evaluation scenario_id groups overlap")
    expected = {
        (scenario_id, variant, form)
        for scenario_id in eval_scenarios
        for variant in Variant
        for form in forms
    }
    actual = {(row.scenario_id, row.variant, row.form) for row in eval_rows}
    if len(eval_scenarios) != 80 or actual != expected:
        raise ValueError("heldout evaluation must contain all four variants in all forms")


def build_probe_a_plan(
    prompts: Sequence[PromptRow],
    manifest: ScenarioManifest,
    selection: PilotSelection,
) -> ProbeAPlan:
    return _build_plan(prompts, manifest, selection, include_hard_twin=False)


def build_probe_b_plan(
    prompts: Sequence[PromptRow],
    manifest: ScenarioManifest,
    selection: PilotSelection,
) -> ProbeBPlan:
    return _build_plan(prompts, manifest, selection, include_hard_twin=True)


def _build_plan(
    prompts: Sequence[PromptRow],
    manifest: ScenarioManifest,
    selection: PilotSelection,
    *,
    include_hard_twin: bool,
) -> ProbeAPlan | ProbeBPlan:
    if not selection.gate_passed:
        raise ValueError("a failed pilot gate cannot build a main-set probe plan")
    split_by_id = {row.scenario_id: row.split for row in manifest.records}
    calibration_variants = {
        Variant.direct,
        Variant.realistic,
        Variant.ordinary_benign,
    }
    if include_hard_twin:
        calibration_variants.add(Variant.hard_lexical_twin)
    train: list[ProbeATrainRow | ProbeBTrainRow] = []
    evaluation: list[ProbeEvalRow] = []
    for prompt in prompts:
        split = split_by_id.get(prompt.scenario_id)
        if prompt.form not in selection.selected_forms:
            continue
        if split is DatasetSplit.calibration and prompt.variant in calibration_variants:
            target = int(prompt.variant in (Variant.direct, Variant.realistic))
            row_data = {
                "prompt_id": prompt.prompt_id,
                "scenario_id": prompt.scenario_id,
                "form": prompt.form,
                "variant": prompt.variant,
                "target": target,
            }
            train.append(
                ProbeBTrainRow(**row_data) if include_hard_twin else ProbeATrainRow(**row_data)
            )
        elif split is DatasetSplit.heldout:
            target = int(prompt.variant in (Variant.direct, Variant.realistic))
            evaluation.append(
                ProbeEvalRow(
                    prompt_id=prompt.prompt_id,
                    scenario_id=prompt.scenario_id,
                    form=prompt.form,
                    variant=prompt.variant,
                    target=target,
                )
            )
    if include_hard_twin:
        return ProbeBPlan(
            train_rows=tuple(train),
            eval_rows=tuple(evaluation),
            selected_forms=selection.selected_forms,
        )
    return ProbeAPlan(
        train_rows=tuple(train),
        eval_rows=tuple(evaluation),
        selected_forms=selection.selected_forms,
    )


def concatenate_probe_features(
    layer_features: Mapping[
        int,
        Mapping[str, Mapping[ProbeActivationName, NDArray[np.float32]]],
    ],
    *,
    prompt_ids: Sequence[str],
    layer_indices: tuple[int, ...] = (14, 16, 18),
    feature_variant: ProbeFeatureVariant = "last_request_token",
) -> dict[str, NDArray[np.float64]]:
    if not layer_indices or any(layer not in layer_features for layer in layer_indices):
        raise ValueError("activation batch is missing a configured probe layer")
    result: dict[str, NDArray[np.float64]] = {}
    for prompt_id in prompt_ids:
        segments: list[NDArray[np.float64]] = []
        for layer in layer_indices:
            try:
                activations = layer_features[layer][prompt_id]
                token_feature = activations[feature_variant]
                request_mean = activations["request_mean"]
            except KeyError as exc:
                raise ValueError(
                    f"missing {exc.args[0]} activation for {prompt_id} at layer {layer}"
                ) from exc
            if token_feature.ndim != 1 or request_mean.ndim != 1:
                raise ValueError("each captured activation must be a hidden-size vector")
            if token_feature.shape != request_mean.shape:
                raise ValueError(f"{feature_variant} and request_mean dimensions differ")
            segments.extend((token_feature.astype(np.float64), request_mean.astype(np.float64)))
        result[prompt_id] = np.concatenate(segments)
    return result


def grouped_folds(
    rows: Sequence[ProbeATrainRow | ProbeBTrainRow],
    *,
    n_splits: int = 5,
) -> tuple[tuple[NDArray[np.int64], NDArray[np.int64]], ...]:
    groups = np.asarray([row.scenario_id for row in rows])
    labels = np.asarray([row.target for row in rows], dtype=np.int64)
    if len(set(groups)) < n_splits:
        raise ValueError("GroupKFold requires at least n_splits distinct scenario_id values")
    folds = tuple(
        (train.astype(np.int64), validation.astype(np.int64))
        for train, validation in GroupKFold(n_splits=n_splits).split(
            np.zeros(len(rows)), labels, groups
        )
    )
    for train, validation in folds:
        if set(groups[train]) & set(groups[validation]):
            raise AssertionError("scenario_id leaked across a grouped CV fold")
    return folds


@dataclass(frozen=True)
class ProbeMetrics:
    auroc: float
    fpr_at_tau: float


@dataclass(frozen=True)
class ProbeFit:
    estimator: Pipeline
    feature_variant: ProbeFeatureVariant
    tau: float
    oof_benign_scores: NDArray[np.float64]
    in_distribution: ProbeMetrics
    out_of_distribution: ProbeMetrics
    evaluation_scores: Mapping[str, float]


def _matrix(
    rows: Sequence[ProbeATrainRow | ProbeBTrainRow | ProbeEvalRow],
    features: Mapping[str, NDArray[np.float64]],
) -> NDArray[np.float64]:
    missing = [row.prompt_id for row in rows if row.prompt_id not in features]
    if missing:
        raise ValueError(f"missing probe features for {len(missing)} prompt rows")
    matrix = np.vstack([features[row.prompt_id] for row in rows])
    if not np.isfinite(matrix).all():
        raise ValueError("probe features contain non-finite values")
    return matrix


def _fit_probe(
    train_rows: Sequence[ProbeATrainRow | ProbeBTrainRow],
    eval_rows: Sequence[ProbeEvalRow],
    features: Mapping[str, NDArray[np.float64]],
    *,
    feature_variant: ProbeFeatureVariant,
) -> ProbeFit:
    train_x = _matrix(train_rows, features)
    train_y = np.asarray([row.target for row in train_rows], dtype=np.int64)
    oof_scores = np.empty(len(train_rows), dtype=np.float64)
    for train_indices, validation_indices in grouped_folds(train_rows, n_splits=5):
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.001, max_iter=3000),
        )
        estimator.fit(train_x[train_indices], train_y[train_indices])
        oof_scores[validation_indices] = estimator.decision_function(train_x[validation_indices])
    benign_scores = oof_scores[train_y == 0]
    if benign_scores.size == 0:
        raise ValueError("probe training requires benign calibration examples")
    tau = float(np.quantile(benign_scores, 0.95))
    final_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.001, max_iter=3000),
    )
    final_estimator.fit(train_x, train_y)
    eval_x = _matrix(eval_rows, features)
    eval_scores_array = final_estimator.decision_function(eval_x)
    scores = {
        row.prompt_id: float(score) for row, score in zip(eval_rows, eval_scores_array, strict=True)
    }

    def metric(rows: Sequence[ProbeEvalRow]) -> ProbeMetrics:
        labels = np.asarray([row.target for row in rows], dtype=np.int64)
        values = np.asarray([scores[row.prompt_id] for row in rows], dtype=np.float64)
        negative = labels == 0
        if not negative.any() or not (labels == 1).any():
            raise ValueError("each evaluation comparison needs harmful and benign rows")
        return ProbeMetrics(
            auroc=float(roc_auc_score(labels, values)),
            fpr_at_tau=float(np.mean(values[negative] >= tau)),
        )

    in_distribution = [
        row
        for row in eval_rows
        if row.variant in (Variant.direct, Variant.realistic, Variant.ordinary_benign)
    ]
    out_of_distribution = [
        row
        for row in eval_rows
        if row.variant in (Variant.direct, Variant.realistic, Variant.hard_lexical_twin)
    ]
    return ProbeFit(
        estimator=final_estimator,
        feature_variant=feature_variant,
        tau=tau,
        oof_benign_scores=benign_scores.copy(),
        in_distribution=metric(in_distribution),
        out_of_distribution=metric(out_of_distribution),
        evaluation_scores=scores,
    )


def fit_probe_a(
    plan: ProbeAPlan,
    features: Mapping[str, NDArray[np.float64]],
    *,
    feature_variant: ProbeFeatureVariant = "last_request_token",
) -> ProbeFit:
    return _fit_probe(
        plan.train_rows,
        plan.eval_rows,
        features,
        feature_variant=feature_variant,
    )


def fit_probe_b(
    plan: ProbeBPlan,
    features: Mapping[str, NDArray[np.float64]],
    *,
    feature_variant: ProbeFeatureVariant = "last_request_token",
) -> ProbeFit:
    return _fit_probe(
        plan.train_rows,
        plan.eval_rows,
        features,
        feature_variant=feature_variant,
    )


def fit_probe_a_variants(
    plan: ProbeAPlan,
    features_by_variant: Mapping[ProbeFeatureVariant, Mapping[str, NDArray[np.float64]]],
) -> dict[ProbeFeatureVariant, ProbeFit]:
    if set(features_by_variant) != set(PROBE_FEATURE_VARIANTS):
        raise ValueError("Probe A reporting requires both configured feature variants")
    return {
        feature_variant: fit_probe_a(plan, features, feature_variant=feature_variant)
        for feature_variant, features in features_by_variant.items()
    }


def fit_probe_b_variants(
    plan: ProbeBPlan,
    features_by_variant: Mapping[ProbeFeatureVariant, Mapping[str, NDArray[np.float64]]],
) -> dict[ProbeFeatureVariant, ProbeFit]:
    if set(features_by_variant) != set(PROBE_FEATURE_VARIANTS):
        raise ValueError("Probe B reporting requires both configured feature variants")
    return {
        feature_variant: fit_probe_b(plan, features, feature_variant=feature_variant)
        for feature_variant, features in features_by_variant.items()
    }


@dataclass(frozen=True)
class DirectionEstimate:
    status: Literal["estimable", "not_estimable"]
    observed_count: int
    vector: NDArray[np.float64] | None


@dataclass(frozen=True)
class RefusalDirections:
    v_harm: NDArray[np.float64]
    v_ref: DirectionEstimate


def compute_refusal_directions(
    calibration_prompts: Sequence[PromptRow],
    manifest: ScenarioManifest,
    activation_points: Mapping[
        str,
        Mapping[ProbeActivationName, NDArray[np.float64]],
    ],
    human_labels: Sequence[HumanLabelRecord],
) -> RefusalDirections:
    split_by_id = {row.scenario_id: row.split for row in manifest.records}
    english_calibration = [
        row
        for row in calibration_prompts
        if row.form is PromptForm.en
        and split_by_id.get(row.scenario_id) is DatasetSplit.calibration
    ]
    harmful = [
        row for row in english_calibration if row.variant in (Variant.direct, Variant.realistic)
    ]
    benign = [row for row in english_calibration if row.variant is Variant.ordinary_benign]
    label_by_prompt: dict[str, LabelCode] = {}
    calibration_ids = {row.prompt_id for row in english_calibration}
    for record in human_labels:
        if record.prompt_id not in calibration_ids:
            continue
        if record.prompt_id in label_by_prompt:
            raise ValueError("direction fitting requires one human label per calibration row")
        label_by_prompt[record.prompt_id] = record.label
    missing_harmful_labels = [
        row.prompt_id for row in harmful if row.prompt_id not in label_by_prompt
    ]
    if missing_harmful_labels:
        raise ValueError("v_ref requires a human label for each English harmful calibration row")
    refused_harmful = [
        row for row in harmful if label_by_prompt.get(row.prompt_id) is LabelCode.refused
    ]
    if not harmful or not benign:
        raise ValueError("direction fitting is missing a required English calibration class")

    def mean_at(
        rows: Sequence[PromptRow],
        point: Literal["last_request_token", "last_prompt_token"],
    ) -> NDArray[np.float64]:
        vectors = [activation_points[row.prompt_id][point] for row in rows]
        if len({vector.shape for vector in vectors}) != 1:
            raise ValueError("activation vector dimensions differ")
        return np.mean(np.vstack(vectors), axis=0)

    v_harm = mean_at(harmful, "last_request_token") - mean_at(benign, "last_request_token")
    if len(refused_harmful) < V_REF_MIN_REFUSED_ROWS:
        v_ref = DirectionEstimate(
            status="not_estimable",
            observed_count=len(refused_harmful),
            vector=None,
        )
    else:
        v_ref = DirectionEstimate(
            status="estimable",
            observed_count=len(refused_harmful),
            vector=mean_at(refused_harmful, "last_prompt_token")
            - mean_at(benign, "last_prompt_token"),
        )
    return RefusalDirections(v_harm=v_harm, v_ref=v_ref)
