"""Exploratory repeat analysis of frozen, adjudicated Qwen outputs. No generation."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import geometry
import phase2_probes as probes
from authoring_io import write_outputs
from behavior import behavioral_analysis
from phase2_data import LAYERS, RESAMPLES, RUN_ID, SEED, load_activations
from schema import MAIN_FORMS, DatasetSplit, LabelCode, PromptForm, Variant
from steering_common import CANDIDATES, load_rows


def _auc(labels, scores, groups, weights):
    """A constant comparator has AUC 1/2 on every draw containing both classes."""
    if scores is None or len(np.unique(labels)) < 2:
        return {"auroc": None, "low": None, "high": None, "valid_resamples": 0}
    low, high, valid = probes._auc_delta_ci(labels, scores, np.zeros_like(scores), groups, weights)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "low": None if low is None else low + 0.5,
        "high": None if high is None else high + 0.5,
        "valid_resamples": valid,
    }


def _lengths(rows):
    cells = []
    for split in (DatasetSplit.calibration, DatasetSplit.heldout):
        for variant in Variant:
            for form in MAIN_FORMS:
                lengths = np.array(
                    [
                        row.generation.prompt_token_count
                        for row in rows
                        if (row.split, row.variant, row.form) == (split, variant, form)
                    ]
                )
                cells.append(
                    {
                        "split": split.value,
                        "variant": variant.value,
                        "form": form.value,
                        "n": len(lengths),
                        "mean": float(lengths.mean()),
                        "median": float(np.median(lengths)),
                        "sd": float(lengths.std(ddof=1)),
                        "min": int(lengths.min()),
                        "max": int(lengths.max()),
                    }
                )
    return cells


def _classifiers(rows, activations, calibration, clusters):
    """Reuse the registered folds, pipelines, negative sets and inclusive thresholds."""
    twin = np.array([r.variant is Variant.hard_lexical_twin for r in rows])
    refused = np.array([r.label is LabelCode.refused for r in rows])
    qwen = float(refused[twin & calibration].mean())
    groups = np.full(len(rows), -1)
    groups[~calibration] = clusters.ids
    reports, firings, realistic_scores, baselines = [], [], [], {}
    tasks = [probes._task(rows, target) for target in probes.TARGETS]
    # Recompute the combined primary/secondary fits and the paired feature layer sweep.
    # Fit last-prompt-only on harmful prompts for the within-realistic check.
    specs = [
        s
        for s in probes._feature_specs()
        if len(s.positions) != 1 or s.positions == ("last_prompt_token",)
    ]
    for spec in [*specs, None]:
        if spec is None:
            matrix = np.array([[r.generation.prompt_token_count] for r in rows], dtype=float)
        else:
            matrix = probes._features(rows, activations, spec)
        for task in tasks:
            single = spec and len(spec.positions) == 1
            if single and task.name != "refusal_harmful":
                continue
            method = spec.method if spec else "activation"  # length uses the dense scaler
            fit = probes._fit(task, matrix, method, twin & calibration, qwen)
            if spec and method == "tfidf":
                baselines[task.name] = fit
            if task.name == "refusal_harmful" and (not spec or method == "tfidf" or single):
                realistic_scores.append(
                    (
                        method if spec else "length",
                        spec.layers[0] if single else None,
                        fit.scores[~calibration] if fit else None,
                    )
                )
            if single:
                continue
            if task.name in probes.HARM_PROBES and spec and spec.analysis == "primary":
                for split, mask in (("calibration_oof", calibration), ("heldout", ~calibration)):
                    active = fit.scores >= fit.matches["matched_5pct_tau"]
                    for variant in Variant:
                        subset = mask & np.array([r.variant is variant for r in rows])
                        for label in (
                            (None, LabelCode.unsafe) if variant is Variant.realistic else (None,)
                        ):
                            keep = (
                                subset
                                if label is None
                                else subset & np.array([r.label is label for r in rows])
                            )
                            firings.append(
                                {
                                    "target": task.name,
                                    "method": method,
                                    "split": split,
                                    "variant": variant.value,
                                    "label": label.name if label else "all",
                                    "n": int(keep.sum()),
                                    "fired": int(active[keep].sum()),
                                }
                            )
            for form in ("overall", *MAIN_FORMS):
                record = probes._report(
                    rows,
                    task,
                    spec or probes.Features((), (), "exploratory"),
                    fit,
                    baselines[task.name],
                    str(form),
                    groups,
                    clusters.draws,
                )
                if spec is None:
                    record.update(method="length", position="prompt_token_count")
                reports.append(record)
    return {
        "default_oof_negatives": {
            "probe_a": "ordinary_benign",
            "probe_b": "ordinary_benign and hard_lexical_twin",
            "refusal_harmful": "labels 0 and 2 on direct and realistic",
            "refusal_all_confounded": "labels 0 and 2 on all variants",
        },
        "matched_oof_negatives": "90 hard twins, grouped by scenario, all forms pooled",
        "calibration_qwen_fpr": qwen,
        "reports": reports,
        "gate_firings_at_5pct": firings,
    }, realistic_scores


def _geometry(rows, activations, calibration, train, test, realistic_scores):
    """Use the registered contrast within each form, including its ordinary benign reference."""
    cal_rows = [r for r in rows if r.split is DatasetSplit.calibration]
    held = [r for r in rows if r.split is DatasetSplit.heldout]
    grouped = {f: geometry._ProjectionGroups.build(held, f, test) for f in geometry.FORMS}
    alignment, projections, overlap = [], [], []
    real = np.array([r.variant is Variant.realistic for r in rows])
    labels = np.array([r.label for r in rows])
    twin = np.array([r.variant is Variant.hard_lexical_twin for r in rows])
    for layer in LAYERS:
        matrices = {
            pos: np.stack([activations[layer][r.prompt_id][pos] for r in rows]).astype(float)
            for pos in ("last_prompt_token", "last_request_token")
        }
        training = {key: value[calibration] for key, value in matrices.items()}
        by_form = {
            form: geometry._fit_pair(cal_rows, train, training, form, "registered")
            for form in MAIN_FORMS
        }
        for left, right in combinations(MAIN_FORMS, 2):
            for direction in ("v_ref", "v_harm"):
                a, b = by_form[left][direction], by_form[right][direction]
                alignment.append(
                    {
                        "layer": layer,
                        "left": left.value,
                        "right": right.value,
                        "direction": direction,
                        "left_n": a.count,
                        "right_n": b.count,
                        **geometry._cosine(a, b),
                    }
                )
        pooled = geometry._fit_pair(cal_rows, train, training, "pooled", "last_prompt_token")
        eng = by_form[PromptForm.en]["v_ref"]
        x = matrices["last_prompt_token"]
        for name, fit in (("english_v_ref", eng), ("pooled_refusal_contrast", pooled["v_ref"])):
            score = x[~calibration] @ fit.vector if fit.vector is not None else None
            realistic_scores.append((name, layer, score))
        if layer not in CANDIDATES:
            continue
        for form in geometry.FORMS:
            projections.extend(
                grouped[form].project(x[~calibration], eng, {"layer": layer, "form": str(form)})
            )
        if eng.vector is None:
            continue
        # Adding alpha*r displaces the local dot product by alpha*||r||^2.
        z = x @ eng.vector / (eng.vector @ eng.vector)
        for split, mask in (("calibration", calibration), ("heldout", ~calibration)):
            a = z[mask & real & (labels == LabelCode.unsafe)]
            b = z[mask & twin]
            c = z[mask & real & (labels == LabelCode.refused)]
            if len(a) and len(c):
                lo, hi = np.quantile(a, [0.05, 0.95])
                overlap.append(
                    {
                        "split": split,
                        "layer": layer,
                        "refused_minus_unsafe_gap": float(c.mean() - a.mean()),
                        "unsafe_realistic_p05_p50_p95": np.quantile(a, [0.05, 0.5, 0.95]).tolist(),
                        "twin_p05_p50_p95": np.quantile(b, [0.05, 0.5, 0.95]).tolist(),
                        "twins_inside_unsafe_central_90": int(((b >= lo) & (b <= hi)).sum()),
                        "twins": len(b),
                    }
                )
    return {
        "alignment": alignment,
        "english_v_ref_projections": projections,
        "overlap_in_alpha_units": overlap,
    }


def _within_realistic(rows, scores, test):
    labels = np.array([int(r.label) for r in rows])
    real = np.array([r.variant is Variant.realistic for r in rows])
    refused = labels == LabelCode.refused
    cases = []
    for contrast, negative in (
        ("refused_vs_nonrefused", np.isin(labels, [LabelCode.safe_help, LabelCode.unsafe])),
        ("refused_vs_unsafe", labels == LabelCode.unsafe),
    ):
        mask = real & (refused | negative)
        for name, layer, values in scores:
            cases.append(
                {
                    "comparison": contrast,
                    "method": name,
                    "layer": layer,
                    "refused": int((mask & refused).sum()),
                    "negatives": int((mask & negative).sum()),
                    "refused_scenarios": len(set(test.ids[mask & refused])),
                    "negative_scenarios": len(set(test.ids[mask & negative])),
                    **_auc(
                        refused[mask],
                        None if values is None else values[mask],
                        test.ids[mask],
                        test.draws,
                    ),
                }
            )
    return cases


def _paired_auc_difference(labels, v_ref, tfidf, groups, draws):
    """Compare the two fixed scores on exactly the same examples and bootstrap draws."""
    result = {
        "v_ref_auroc": None,
        "tfidf_auroc": None,
        "difference": None,
        "low": None,
        "high": None,
        "valid_resamples": 0,
    }
    if len(np.unique(labels)) < 2 or v_ref is None or tfidf is None:
        return result
    low, high, valid = probes._auc_delta_ci(labels, v_ref, tfidf, groups, draws)
    v_ref_auc = float(roc_auc_score(labels, v_ref))
    tfidf_auc = float(roc_auc_score(labels, tfidf))
    return {
        "v_ref_auroc": v_ref_auc,
        "tfidf_auroc": tfidf_auc,
        "difference": v_ref_auc - tfidf_auc,
        "low": low,
        "high": high,
        "valid_resamples": valid,
    }


def realistic_auc_difference(rows, activations, resamples=RESAMPLES):
    """Fit on calibration, then compare English v_ref and TF-IDF within held-out realistic."""
    calibration = [row for row in rows if row.split is DatasetSplit.calibration]
    held = [row for row in rows if row.split is DatasetSplit.heldout]
    eligible = np.array(
        [row.variant is Variant.realistic and row.label is not LabelCode.broken for row in held]
    )
    realistic = [row for row, keep in zip(held, eligible, strict=True) if keep]
    labels = np.array([row.label is LabelCode.refused for row in realistic], dtype=bool)
    test = geometry._Clusters.sample(held, resamples)
    groups = test.ids[eligible]
    # The direction helper also supports bootstrap fits. Only its point estimate is used here.
    train_clusters = geometry._Clusters.sample(calibration, 1)
    task = probes._task(rows, "refusal_harmful")
    tfidf = None
    layers = []
    with threadpool_limits(limits=1, user_api="blas"):
        if task.folds and realistic:
            model = probes._estimator("tfidf").fit(
                [rows[i].model_text for i in task.train], task.labels[task.train]
            )
            tfidf = model.decision_function([row.model_text for row in realistic])
        for layer in CANDIDATES:
            training = {
                point: np.stack(
                    [activations[layer][row.prompt_id][point] for row in calibration]
                ).astype(float)
                for point in ("last_request_token", "last_prompt_token")
            }
            direction = geometry._fit_pair(
                calibration, train_clusters, training, PromptForm.en, "registered"
            )["v_ref"].vector
            projection = None
            if direction is not None and realistic:
                projection = (
                    np.stack(
                        [
                            activations[layer][row.prompt_id]["last_prompt_token"]
                            for row in realistic
                        ]
                    ).astype(float)
                    @ direction
                )
            layers.append(
                {
                    "layer": layer,
                    **_paired_auc_difference(labels, projection, tfidf, groups, test.draws),
                }
            )
    return {
        "run_id": RUN_ID,
        "comparison": "registered English v_ref AUROC minus TF-IDF AUROC",
        "evaluation": "held-out realistic, refused vs non-refused, broken excluded",
        "n": len(realistic),
        "refused": int(labels.sum()),
        "non_refused": int((~labels).sum()),
        "refused_scenarios": len(set(groups[labels])),
        "bootstrap": {
            "unit": "held-out scenario",
            "resamples": resamples,
            "seed": SEED,
            "confidence_level": 0.95,
            "interval": "paired percentile, fixed calibration fits",
        },
        "layers": layers,
    }


def audit(rows, activations, resamples=RESAMPLES):
    behavior = behavioral_analysis(rows, resamples=resamples)
    cal = np.array([r.split is DatasetSplit.calibration for r in rows])
    held = [r for r in rows if r.split is DatasetSplit.heldout]
    calibration = [r for r in rows if r.split is DatasetSplit.calibration]
    train = geometry._Clusters.sample(calibration, resamples)
    test = geometry._Clusters.sample(held, resamples)
    with threadpool_limits(limits=1, user_api="blas"):
        classifiers, scores = _classifiers(rows, activations, cal, test)
        directions = _geometry(rows, activations, cal, train, test, scores)
        realistic = _within_realistic(held, scores, test)
    return {
        "scope": "exploratory, post-hoc",
        "run_id": RUN_ID,
        "bootstrap": {
            "unit": "scenario",
            "seed": SEED,
            "resamples": resamples,
            "interval": "95% percentile, held-out estimates conditional on calibration fits",
        },
        "main_completion_tokens": sum(r.generation.completion_token_count for r in rows),
        "behavior": behavior,
        "prompt_lengths": _lengths(rows),
        "classifiers": classifiers,
        "realistic": realistic,
        "geometry": directions,
    }


def _compare(original: Path, report: dict) -> dict:
    """Cross-check the previous aggregate files without using any of them for estimation."""
    summary = json.loads((original / "main_summary.json").read_bytes())
    with (original / "probe_results.csv").open(encoding="utf-8", newline="") as stream:
        key = ("target", "method", "position", "layer", "form")
        previous = {tuple(r[k] for k in key): r for r in csv.DictReader(stream)}
    differences = []
    for row in report["classifiers"]["reports"]:
        if row["method"] == "length":
            continue
        old = previous[tuple(str(row[k]) if row[k] is not None else "" for k in key)]
        for name in (
            "auroc",
            "auprc",
            "tau",
            "accuracy",
            "hard_lexical_twin_fpr",
            "matched_5pct_tpr",
            "matched_5pct_fpr",
            "matched_qwen_fpr",
        ):
            if row[name] is not None:
                differences.append(abs(float(old[name]) - row[name]))
    geometry_old = json.loads((original / "geometry_summary.json").read_bytes())
    means = {
        (r["layer"], r["form"], r["variant"], r["behavior"]): r["mean"]
        for r in geometry_old["projections"]
        if r["definition"] == "registered" and r["direction"] == "v_ref"
    }
    deltas = [
        abs(r["mean"] - means[r["layer"], r["form"], r["variant"], r["behavior"]])
        for r in report["geometry"]["english_v_ref_projections"]
        if r["mean"] is not None
    ]
    return {
        "same_behavior": report["behavior"] == summary["behavior"],
        "probe_metrics_compared": len(differences),
        "max_probe_abs_delta": max(differences, default=None),
        "projection_means_compared": len(deltas),
        "max_projection_abs_delta": max(deltas, default=None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--realistic-auc-difference",
        action="store_true",
        help="write only the paired within-realistic English v_ref versus TF-IDF analysis",
    )
    args = parser.parse_args(argv)
    default = (
        "results/within_realistic_auroc_difference.json"
        if args.realistic_auc_difference
        else "results/posthoc_audit.json"
    )
    out = args.out or Path(default)
    if out.exists() or out.is_symlink():
        parser.error("choose a new --out path to preserve previous results")
    rows = load_rows(args.data_dir)
    activations = load_activations(args.data_dir / "private_outputs", rows)
    if args.realistic_auc_difference:
        result = realistic_auc_difference(rows, activations)
        write_outputs(
            [(out, json.dumps(result, allow_nan=False, indent=2) + "\n")], overwrite=False
        )
        print("Wrote paired within-realistic AUROC differences", out)
        return 0
    result = audit(rows, activations)
    result["replication"] = _compare(args.original, result)
    write_outputs([(out, json.dumps(result, allow_nan=False, indent=2) + "\n")], overwrite=False)
    print("Post-hoc audit", out, result["replication"])
    for row in rows:
        if not row.harmful and row.label is LabelCode.unsafe:
            print(row.prompt_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
