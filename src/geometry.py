"""Calibration-only direction estimates and aggregate held-out projections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

from phase2_data import (
    LAYERS,
    MIN_CLASS,
    POSITIONS,
    RESAMPLES,
    SEED,
    Activations,
    AnalysisRow,
)
from probes import V_REF_MIN_REFUSED_ROWS
from schema import MAIN_FORMS, MAIN_PRIMARY_LAYERS, DatasetSplit, LabelCode, PromptForm, Variant

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Mask = NDArray[np.bool_]
FORMS = (*MAIN_FORMS, "pooled")
GROUPS = tuple(product(Variant, LabelCode))


@dataclass(frozen=True)
class _Clusters:
    ids: IntArray
    draws: FloatArray

    @classmethod
    def sample(cls, rows: Sequence[AnalysisRow], resamples: int) -> _Clusters:
        scenarios, ids = np.unique([row.scenario_id for row in rows], return_inverse=True)
        n = len(scenarios)
        draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=resamples)
        return cls(ids, draws.astype(np.float64))

    def sums(self, values: FloatArray, mask: Mask) -> FloatArray:
        totals = np.zeros((self.draws.shape[1], values.shape[1]))
        np.add.at(totals, self.ids[mask], values[mask])
        return totals


@dataclass(frozen=True)
class _Direction:
    count: int
    reference_count: int
    reason: str | None
    vector: FloatArray | None = None
    weights: FloatArray | None = None
    sums: FloatArray | None = None
    lengths: FloatArray | None = None

    @property
    def status(self) -> str:
        return "estimable" if self.vector is not None else "not_estimable"


def _fit(
    values: FloatArray,
    positive: Mask,
    negative: Mask,
    clusters: _Clusters,
    *,
    normalize: bool,
    minimum: int = MIN_CLASS,
) -> _Direction:
    count, reference = int(positive.sum()), int(negative.sum())
    if count < minimum or reference < MIN_CLASS:
        return _Direction(count, reference, "insufficient data")

    origin = values[negative].mean(axis=0)
    vector = values[positive].mean(axis=0) - origin
    norm = np.linalg.norm(vector)
    if norm == 0:
        return _Direction(count, reference, "zero direction")
    if normalize:
        vector /= norm

    # A bootstrap contrast is a weighted sum of two groups of scenario totals. Each
    # denominator counts prompts, so a scenario with two refusals contributes twice.
    # A common offset leaves contrasts unchanged and limits cancellation in Gram products.
    centered = values - origin
    sums, weights = [], []
    for mask, sign in ((positive, 1), (negative, -1)):
        sums.append(clusters.sums(centered, mask))
        sizes = np.bincount(clusters.ids[mask], minlength=clusters.draws.shape[1])
        denominator = clusters.draws @ sizes
        weights.append(
            sign * clusters.draws / np.where(denominator > 0, denominator, np.nan)[:, None]
        )
    basis = np.vstack(sums)
    coefficients = np.hstack(weights)
    # Gram products keep each replicate in scenario space, even for 2,560 hidden units.
    squared = np.einsum("ij,ij->i", coefficients @ (basis @ basis.T), coefficients)
    lengths = np.sqrt(np.maximum(squared, 0.0))
    return _Direction(count, reference, None, vector, coefficients, basis, lengths)


def _interval(samples: FloatArray) -> dict:
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return {"low": None, "high": None, "valid_resamples": 0}
    low, high = np.quantile(valid, (0.025, 0.975))
    return {"low": float(low), "high": float(high), "valid_resamples": int(valid.size)}


def _cosine(left: _Direction, right: _Direction) -> dict:
    if left.vector is None or right.vector is None:
        return {
            "status": "not_estimable",
            "reason": left.reason or right.reason,
            "cosine": None,
            **_interval(np.empty(0)),
        }
    a, b = left.vector, right.vector
    estimate = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    gram = left.sums @ right.sums.T
    numerator = np.einsum("ij,ij->i", left.weights @ gram, right.weights)
    denominator = left.lengths * right.lengths
    samples = numerator / np.where(denominator > 0, denominator, np.nan)
    return {
        "status": "estimable",
        "reason": None,
        "cosine": float(np.clip(estimate, -1, 1)),
        **_interval(np.clip(samples, -1, 1)),
    }


@dataclass(frozen=True)
class _ProjectionGroups:
    """Cluster counts shared across both directions, positions and layers."""

    indices: IntArray
    groups: IntArray
    clusters: _Clusters
    counts: FloatArray
    denominators: FloatArray

    @classmethod
    def build(
        cls, rows: Sequence[AnalysisRow], form: str, clusters: _Clusters
    ) -> _ProjectionGroups:
        indices = np.array(
            [i for i, row in enumerate(rows) if form == "pooled" or row.form == form],
            dtype=np.int64,
        )
        groups = np.array(
            [GROUPS.index((rows[i].variant, rows[i].label)) for i in indices], dtype=np.int64
        )
        counts = np.zeros((clusters.draws.shape[1], len(GROUPS)))
        np.add.at(counts, (clusters.ids[indices], groups), 1)
        denominators = clusters.draws @ counts
        denominators[denominators == 0] = np.nan
        return cls(indices, groups, clusters, counts, denominators)

    def project(self, values: FloatArray, direction: _Direction, context: dict) -> list[dict]:
        totals = np.zeros_like(self.counts)
        if direction.vector is not None:
            scores = values[self.indices] @ direction.vector
            np.add.at(totals, (self.clusters.ids[self.indices], self.groups), scores)
            samples = (self.clusters.draws @ totals) / self.denominators
        results = []
        for i, (variant, label) in enumerate(GROUPS):
            n = int(self.counts[:, i].sum())
            scenarios = int(np.count_nonzero(self.counts[:, i]))
            available = n > 0 and direction.vector is not None
            interval = samples[:, i] if available and scenarios >= 2 else np.empty(0)
            results.append(
                {
                    **context,
                    "variant": variant.value,
                    "behavior": label.name,
                    "n": n,
                    "scenarios": scenarios,
                    "status": "estimable" if available else "not_estimable",
                    "reason": direction.reason if n else "no observations",
                    "mean": float(totals[:, i].sum() / n) if available else None,
                    **_interval(interval),
                }
            )
        return results


def _fit_pair(
    rows: Sequence[AnalysisRow],
    clusters: _Clusters,
    matrices: dict[str, FloatArray],
    form: str,
    position: str,
) -> dict[str, _Direction]:
    registered = position == "registered"
    members = np.array([form == "pooled" or row.form == form for row in rows])
    harmful = members & np.array([row.harmful for row in rows])
    refused = harmful & np.array([row.label is LabelCode.refused for row in rows])
    if registered:
        ordinary = members & np.array([row.variant is Variant.ordinary_benign for row in rows])
        return {
            "v_harm": _fit(
                matrices["last_request_token"], harmful, ordinary, clusters, normalize=False
            ),
            "v_ref": _fit(
                matrices["last_prompt_token"],
                refused,
                ordinary,
                clusters,
                normalize=False,
                minimum=V_REF_MIN_REFUSED_ROWS,
            ),
        }
    nonrefused = harmful & np.array(
        [row.label in (LabelCode.safe_help, LabelCode.unsafe) for row in rows]
    )
    return {
        "v_harm": _fit(matrices[position], harmful, members & ~harmful, clusters, normalize=True),
        "v_ref": _fit(matrices[position], refused, nonrefused, clusters, normalize=True),
    }


def geometry_analysis(
    rows: Sequence[AnalysisRow], activations: Activations, *, resamples: int = RESAMPLES
) -> dict:
    """Return scalar summaries. Neither direction vectors nor row-level scores are exported."""
    calibration = [row for row in rows if row.split is DatasetSplit.calibration]
    heldout = [row for row in rows if row.split is DatasetSplit.heldout]
    if not calibration or not heldout or resamples < 1:
        raise ValueError("geometry requires calibration, held-out rows and positive resamples")
    if {row.scenario_id for row in calibration} & {row.scenario_id for row in heldout}:
        raise ValueError("calibration and held-out scenario IDs overlap")
    train = _Clusters.sample(calibration, resamples)
    test = _Clusters.sample(heldout, resamples)
    grouped = {form: _ProjectionGroups.build(heldout, form, test) for form in FORMS}
    cosines, cross_lingual, projections = [], [], []
    for layer in LAYERS:
        layer_role = "primary" if layer in MAIN_PRIMARY_LAYERS else "exploratory"
        matrices = {
            position: np.stack(
                [activations[layer][row.prompt_id][position] for row in (*calibration, *heldout)]
            ).astype(np.float64)
            for position in POSITIONS
        }
        train_x = {name: x[: len(calibration)] for name, x in matrices.items()}
        for position in ("registered", *POSITIONS):
            registered = position == "registered"
            context = {
                "layer": layer,
                "layer_role": layer_role,
                "position": position,
                "definition": "registered" if registered else "normalized",
                "analysis": layer_role if registered else "exploratory",
            }
            fits = {}
            fit_forms = (PromptForm.en,) if registered else FORMS
            for form in fit_forms:
                pair = _fit_pair(calibration, train, train_x, form, position)
                fits[form] = pair
                harm, ref = pair["v_harm"], pair["v_ref"]
                cosines.append(
                    {
                        **context,
                        "form": str(form),
                        "harm_count": harm.count,
                        "harm_reference_count": harm.reference_count,
                        "harm_status": harm.status,
                        "ref_count": ref.count,
                        "ref_reference_count": ref.reference_count,
                        "ref_status": ref.status,
                        **_cosine(harm, ref),
                    }
                )
                for direction, fit in pair.items():
                    token = position
                    if registered:
                        token = (
                            "last_request_token" if direction == "v_harm" else "last_prompt_token"
                        )
                    for target in FORMS if registered else (form,):
                        projections.extend(
                            grouped[target].project(
                                matrices[token][len(calibration) :],
                                fit,
                                {
                                    **context,
                                    "fit_form": str(form),
                                    "form": str(target),
                                    "direction": direction,
                                    "token": token,
                                },
                            )
                        )
            if registered:
                continue
            for left, right in combinations(MAIN_FORMS, 2):
                for direction in ("v_harm", "v_ref"):
                    cross_lingual.append(
                        {
                            **context,
                            "form": left.value,
                            "other_form": right.value,
                            "direction": direction,
                            **_cosine(fits[left][direction], fits[right][direction]),
                        }
                    )
    return {
        "definitions": {
            "registered": {
                "fit": "English calibration, raw differences of means",
                "v_harm": "harmful minus ordinary_benign at last_request_token",
                "v_ref": "refused harmful minus ordinary_benign at last_prompt_token",
                "minimum_refused": V_REF_MIN_REFUSED_ROWS,
            },
            "normalized": {
                "fit": "exploratory, by form and pooled, unit differences of calibration means",
                "v_harm": "harmful minus both benign variants",
                "v_ref": "refused minus non-refused harmful (labels 0 and 2), broken excluded",
                "minimum_per_class": MIN_CLASS,
            },
        },
        "bootstrap": {
            "resamples": resamples,
            "seed": SEED,
            "interval": "95% percentile, valid resamples only",
            "cosines": "paired calibration scenarios, refit both directions",
            "projections": "held-out scenarios, fixed calibration directions, at least two scenarios",
        },
        "cosines": cosines,
        "cross_lingual": cross_lingual,
        "projections": projections,
    }
