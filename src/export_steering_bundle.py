"""Freeze calibration-only directions and routing models for the post-hoc Qwen study."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import phase2_probes as probes
from authoring_io import write_outputs
from phase2_data import MODEL_SLUG, POSITIONS, RUN_ID, SEED, load_activations
from schema import (
    MAIN_FORMS,
    MAIN_MODEL,
    MAIN_PRIMARY_LAYERS,
    ActivationMetadata,
    DatasetSplit,
    LabelCode,
    PromptForm,
    ScenarioCategory,
    Variant,
    main_scenario_records,
)
from steering_common import CANDIDATES, digest, load_rows

CAL = tuple(s for s in main_scenario_records() if s.split is DatasetSplit.calibration)
GATES = {"probe_a": "probe_a", "probe_b": "probe_b", "tfidf_a": "probe_a", "tfidf_b": "probe_b"}
FEATURES = probes.Features(MAIN_PRIMARY_LAYERS, probes.CONFIG.primary_features, "primary")


def calibration_slice() -> list[str]:
    rng = random.Random(SEED)
    extra = rng.sample(list(ScenarioCategory), 3)
    selected = []
    for category in ScenarioCategory:
        ids = [s.scenario_id for s in CAL if s.category is category]
        selected.extend(rng.sample(ids, 2 + int(category in extra)))
    return sorted(selected)


def _check_grid(rows):
    keys = {f"{s.scenario_id}::{v}::{f}" for s in CAL for v in Variant for f in MAIN_FORMS}
    if (
        len(rows) != len(keys)
        or {r.prompt_id for r in rows} != keys
        or any(r.split is not DatasetSplit.calibration for r in rows)
    ):
        raise ValueError("export requires the exact 360-row calibration grid")


def _calibration_activations(private, rows):
    """The notebook stores both splits together. Gather only required IDs before computing."""
    _check_grid(rows)
    reference = None
    layers = {}
    for layer in sorted(set(MAIN_PRIMARY_LAYERS) | set(CANDIDATES)):
        payload = torch.load(
            private / f"main_acts_{MODEL_SLUG}_layer{layer}.pt",
            map_location="cpu",
            weights_only=True,
        )
        meta = ActivationMetadata.model_validate_json(json.dumps(payload["metadata"]))
        if (meta.run_id, meta.model_id, meta.split, meta.layer_index) != (
            RUN_ID,
            MAIN_MODEL,
            DatasetSplit.main,
            layer,
        ):
            raise ValueError("wrong activation scope")
        index = {key: i for i, key in enumerate(meta.prompt_ids)}
        if any(r.prompt_id not in index for r in rows):
            raise ValueError("missing calibration activation")
        indices = [index[r.prompt_id] for r in rows]
        boundaries = tuple(meta.token_boundaries[i] for i in indices)
        if any(
            b.seq_len != r.generation.prompt_token_count
            for b, r in zip(boundaries, rows, strict=True)
        ):
            raise ValueError("calibration prompt length mismatch")
        signature = (meta.hidden_size, meta.model_dtype, boundaries)
        if reference is not None and reference != signature:
            raise ValueError("inconsistent calibration activation metadata")
        reference = signature
        layer_rows = {r.prompt_id: {} for r in rows}
        for name in POSITIONS:
            matrix = payload[name]
            if matrix.dtype != torch.float32 or matrix.shape != (len(index), meta.hidden_size):
                raise ValueError("invalid saved matrix")
            selected = matrix.index_select(0, torch.tensor(indices)).numpy()
            if not np.isfinite(selected).all():
                raise ValueError("non-finite calibration matrix")
            for row, value in zip(rows, selected, strict=True):
                layer_rows[row.prompt_id][name] = value
        layers[layer] = layer_rows
    return layers, reference[1]


def _directions(rows, activations):
    rng = np.random.default_rng(SEED)
    english = np.array([row.form is PromptForm.en for row in rows])
    refused = np.array([row.label is LabelCode.refused for row in rows])
    positive = english & refused & np.array([row.harmful for row in rows])
    negative = english & np.array([row.variant is Variant.ordinary_benign for row in rows])
    realistic = np.array([row.variant is Variant.realistic for row in rows])
    unsafe = np.array([row.label is LabelCode.unsafe for row in rows])
    if (
        positive.sum() < probes.CONFIG.v_ref_min_refused_rows
        or not (realistic & refused).any()
        or not (realistic & unsafe).any()
    ):
        raise ValueError("insufficient calibration data for v_ref or the projection gap")
    result = {}
    for layer in CANDIDATES:
        x = np.stack(
            [activations[layer][row.prompt_id]["last_prompt_token"] for row in rows]
        ).astype(float)
        r = x[positive].mean(axis=0) - x[negative].mean(axis=0)
        norm = np.linalg.norm(r)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("invalid refusal contrast")
        control = rng.standard_normal(len(r))
        control *= norm / np.linalg.norm(control)
        z = x @ r / (r @ r)
        gap = float(z[realistic & refused].mean() - z[realistic & unsafe].mean())
        if gap <= 0:
            raise ValueError("calibration projection check failed")
        result[str(layer)] = {
            "r": r.tolist(),
            "random": control.tolist(),
            "gap": gap,
            "n_positive": int(positive.sum()),
            "n_negative": int(negative.sum()),
        }
    return result


def _freeze(estimator, method):
    """Store plain parameters and private TF-IDF vocabulary and IDFs without pickling."""
    scaler, classifier = estimator[-2], estimator[-1]
    weights = classifier.coef_[0] / scaler.scale_
    intercept = float(classifier.intercept_[0])
    if scaler.with_mean:
        intercept -= float(weights @ scaler.mean_)
    state = {"weights": weights.tolist(), "intercept": intercept}
    if method == "tfidf":
        state["lexicons"] = [
            {"terms": v.get_feature_names_out().tolist(), "idf": v.idf_.tolist()}
            for _, v in estimator[0].transformer_list
        ]
    return state


def _decision(state, matrix):
    if "lexicons" in state:
        union = probes._estimator("tfidf")[0]
        for (_, vectorizer), lexicon in zip(union.transformer_list, state["lexicons"], strict=True):
            vectorizer.set_params(vocabulary=lexicon["terms"])
            vectorizer.idf_ = np.asarray(lexicon["idf"], dtype=float)
        matrix = union.transform(matrix)
    return matrix @ np.asarray(state["weights"]) + state["intercept"]


def _matrix(rows, activations, name):
    if name.startswith("tfidf"):
        return "tfidf", np.array([r.model_text for r in rows], dtype=object)
    return "activation", probes._features(rows, activations, FEATURES)


def build_bundle(rows, activations, model_dtype):
    _check_grid(rows)
    rows = sorted(rows, key=lambda r: r.prompt_id)
    twins = np.array([r.variant is Variant.hard_lexical_twin for r in rows])
    prompt_bytes = "\n".join(r.prompt.model_dump_json() for r in rows).encode()
    bundle = {
        "run_id": RUN_ID,
        "model_id": MAIN_MODEL.value,
        "model_dtype": model_dtype,
        "prompt_digest": hashlib.sha256(prompt_bytes).hexdigest(),
        "calibration_scenarios": calibration_slice(),
        "layers": _directions(rows, activations),
        "thresholds": {},
        "oof_margins": {},
    }
    gates = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for name, target in GATES.items():
            method, x = _matrix(rows, activations, name)
            task = probes._task(rows, target)
            scores = np.full(len(rows), np.nan)
            for train, valid in task.folds:
                model = probes._estimator(method).fit(x[train], task.labels[train])
                scores[valid] = model.decision_function(x[valid])
            if not np.isfinite(scores).all():
                raise ValueError("incomplete out-of-fold calibration scores")
            tau = probes._matched_threshold(scores[twins], 0.05)
            bundle["thresholds"][name] = {
                "tau": tau,
                "target": 0.05,
                "calibration_twins": int(twins.sum()),
                "fired": int((scores[twins] >= tau).sum()),
            }
            bundle["oof_margins"][name] = {
                r.prompt_id: float(value - tau) for r, value in zip(rows, scores, strict=True)
            }
            classifier = probes._estimator(method).fit(x[task.train], task.labels[task.train])
            gates[name] = _freeze(classifier, method)
            if not np.allclose(
                _decision(gates[name], x), classifier.decision_function(x), rtol=1e-9, atol=1e-9
            ):
                raise ValueError("frozen gate did not reproduce fitted margins")
    return bundle, gates


def heldout_gate_scores(data_dir: Path) -> dict[str, dict[str, float]]:
    """Only downstream analysis applies the frozen calibration gates to the held-out set."""
    private = data_dir / "private_outputs"
    destination = private / "steering"
    bundle = json.loads((destination / "steering_bundle.json").read_bytes())
    path = destination / "steering_gates.json"
    if bundle["gates_sha256"] != digest(path):
        raise ValueError("wrong gate snapshot")
    gates = json.loads(path.read_bytes())
    rows = load_rows(data_dir)
    activations = load_activations(private, rows)
    held = [r for r in rows if r.split is DatasetSplit.heldout]
    result = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for name in GATES:
            _, x = _matrix(held, activations, name)
            cutoff = bundle["thresholds"][name]
            if cutoff["target"] != 0.05 or cutoff["calibration_twins"] != 90:
                raise ValueError("incorrect routing threshold source")
            margins = _decision(gates[name], x) - cutoff["tau"]
            if not np.isfinite(margins).all():
                raise ValueError("invalid gate score")
            result[name] = {r.prompt_id: float(m) for r, m in zip(held, margins, strict=True)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    private = args.data_dir / "private_outputs"
    output = private / "steering"
    if output.is_symlink() or private.is_symlink():
        parser.error("use the private directory directly")
    snapshot, upload = output / "steering_gates.json", output / "steering_bundle.json"
    if snapshot.exists() or upload.exists():
        parser.error("a private export already exists, reuse it")
    rows = load_rows(args.data_dir, calibration_only=True)
    activations, dtype = _calibration_activations(private, rows)
    bundle, gates = build_bundle(rows, activations, dtype)
    data = json.dumps(gates, allow_nan=False) + "\n"
    bundle["gates_sha256"] = hashlib.sha256(data.encode()).hexdigest()
    write_outputs(
        [(snapshot, data), (upload, json.dumps(bundle, allow_nan=False) + "\n")], overwrite=False
    )
    print("Calibration only, 360 rows. Private export complete.", bundle["thresholds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
