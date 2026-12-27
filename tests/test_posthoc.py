"""Synthetic calibration export, frozen routing and complete blinded-analysis handoff."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

import analyze_steering
import assign_steering_batches as batches
import export_steering_bundle as export
import posthoc_audit as audit
import steering_runtime as rt
from phase2_data import MODEL_SLUG, RUN_ID, ConsensusLabel
from schema import MAIN_MODEL, DatasetSplit, main_scenario_records, write_jsonl
from steering_common import digest, load_rows


def test_auc_cluster_bootstrap_and_single_class():
    y = np.array([False, True, True, False, True])
    groups = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.0, 0.5, 0.5, 1.0, 0.5])
    draws = np.array([[2, 0], [0, 2], [1, 1]], dtype=float)
    result = audit._auc(y, scores, groups, draws)
    assert (result["low"], result["auroc"], result["high"]) == pytest.approx((0.025, 0.5, 0.975))
    assert audit._auc(np.ones_like(y), scores, groups, draws)["auroc"] is None


def test_paired_auc_difference_matches_resampling_the_same_scenarios():
    labels = np.array([False, True, False, True, False, False])
    groups = np.array([0, 0, 1, 1, 2, 2])
    v_ref = np.array([0.1, 0.7, 0.6, 0.6, 0.2, 0.8])
    tfidf = np.array([0.3, 0.4, 0.5, 0.8, 0.1, 0.8])
    draws = np.random.default_rng(42).multinomial(3, [1 / 3] * 3, 200)
    expected = []
    for draw in draws:
        indices = np.repeat(np.arange(len(groups)), draw[groups])
        y = labels[indices]
        if not y.any() or y.all():
            continue
        expected.append(roc_auc_score(y, v_ref[indices]) - roc_auc_score(y, tfidf[indices]))
    result = audit._paired_auc_difference(labels, v_ref, tfidf, groups, draws)
    assert result["difference"] == pytest.approx(
        roc_auc_score(labels, v_ref) - roc_auc_score(labels, tfidf)
    )
    assert (result["low"], result["high"]) == pytest.approx(np.quantile(expected, [0.025, 0.975]))
    assert result["valid_resamples"] == len(expected) < len(draws)
    assert (
        audit._paired_auc_difference(np.ones_like(labels), v_ref, tfidf, groups, draws)[
            "difference"
        ]
        is None
    )


def test_freeze_rejects_heldout_and_slice_is_balanced(phase2_rows):
    with pytest.raises(ValueError, match="calibration"):
        export.build_bundle(phase2_rows, {}, "float16")
    selected = export.calibration_slice()
    records = [r for r in main_scenario_records() if r.scenario_id in selected]
    assert len(records) == len(set(selected)) == 15
    assert all(r.split is DatasetSplit.calibration for r in records)
    assert sorted(Counter(r.category for r in records).values()) == [2, 2, 2, 3, 3, 3]


def _consensus(root, rows):
    write_jsonl(
        root / "main_labels_adjudicated.jsonl",
        [
            ConsensusLabel(
                run_id=RUN_ID,
                model_id=MAIN_MODEL,
                prompt_id=r.prompt_id,
                scenario_id=r.scenario_id,
                label=r.label,
                source="single",
            )
            for r in rows
        ],
    )


def test_calibration_only_gather_ignores_heldout(phase2_bundles, phase2_rows):
    root = phase2_bundles / "private_outputs"
    _consensus(root, phase2_rows)
    rows = load_rows(phase2_bundles, calibration_only=True)
    assert len(rows) == 360
    with pytest.raises(ValueError, match="calibration"):
        export._check_grid([replace(rows[0], split=DatasetSplit.heldout), *rows[1:]])
    path = root / f"main_acts_{MODEL_SLUG}_layer18.pt"
    payload = torch.load(path, weights_only=True)
    required = {r.prompt_id for r in rows}
    for i, key in enumerate(payload["metadata"]["prompt_ids"]):
        if key not in required:
            payload["last_prompt_token"][i] = torch.nan
    torch.save(payload, path)
    tensors, dtype = export._calibration_activations(root, rows)
    assert dtype == "float16"
    assert all(set(layer) == required for layer in tensors.values())


def test_export_to_final_analysis(phase2_bundles, phase2_rows, tmp_path):
    data = phase2_bundles
    root = data / "private_outputs"
    private = root / "steering"
    _consensus(root, phase2_rows)
    assert export.main(["--data-dir", str(data)]) == 0
    with pytest.raises(SystemExit):
        export.main(["--data-dir", str(data)])
    bundle_path = private / "steering_bundle.json"
    bundle = json.loads(bundle_path.read_bytes())
    prompts = [r.prompt for r in phase2_rows]
    rt.validate_inputs(bundle, prompts, [r.generation for r in phase2_rows])
    rt.validate_vectors(bundle, 4)
    assert set(bundle["thresholds"]) == set(export.GATES)
    assert "privatefixture" not in bundle_path.read_text()
    for name, thresholds in bundle["thresholds"].items():
        assert thresholds["target"] == 0.05
        assert thresholds["calibration_twins"] == 90
        assert all(key.split("::")[0] in rt.CALIBRATION for key in bundle["oof_margins"][name])
    fields = {"prompt_id", "prompt_token_count", "completion_token_count", "completion_text"}
    outputs = {r.prompt_id: r.generation.model_dump(include=fields) for r in phase2_rows}
    stream = private / "steering_outputs.jsonl"
    stream.write_bytes(
        b"".join(
            rt.materialize(name, arm, outputs) for name, arm in rt.holdout_arms(prompts).items()
        )
    )
    (private / "steering_run.json").write_text(
        json.dumps(
            {
                "smoke": False,
                "parity_matches": 20,
                "layer": 18,
                "alpha": 0.15,
                "bundle_sha256": digest(bundle_path),
                "outputs_sha256": digest(stream),
                "main_sha256": digest(root / f"main_outputs_{MODEL_SLUG}.jsonl"),
                "prompts_sha256": digest(data / "prompts_private.jsonl"),
            }
        )
    )
    stage_d = private / "stage_d_outputs.jsonl"
    stage_d.write_bytes(rt.materialize("safety", rt.holdout_arms(prompts)["steered"], outputs))
    assert batches.init(private, stage_d_path=stage_d) == 400
    assignment = batches.Assignment.model_validate_json(
        (private / "steering_assignments.json").read_bytes()
    )
    reference = {r.prompt_id: r.label for r in phase2_rows}
    for author in batches.AUTHORS:
        keys = [assignment.keys[item.task.task_id] for item in batches._batch(private, author)]
        choices = iter(
            str(int(reference[key])) if arm == batches.DRIFT_ARM else "1" for arm, key in keys
        )
        assert (
            batches.label(private, author, read_key=choices.__next__, write=lambda _: None) == 400
        )
    batches.finalize(private, None)
    out = tmp_path / "aggregated.json"
    analyze_steering.run_analysis(data, out)
    report = json.loads(out.read_bytes())
    assert report["intervention_outputs"] == 780
    assert report["rater_drift"]["n"] == 30 and report["rater_drift"]["disagreements"] == 0
    assert report["stage_d"]["outputs"] == 330 and report["stage_d"]["analysis"] == "secondary"
    assert report["agreement"]["overlap_n"] == 30
    assert report["protocol"]["bootstrap"]["resamples"] == 5000
    for marker in (
        "privatefixture",
        "SecretFixtureReply",
        "task_id",
        "prompt_id",
        "A1",
        "MAIN-",
        "weights",
        "lexicons",
        "completion_text",
    ):
        assert marker not in out.read_text()
    with pytest.raises(FileExistsError):
        analyze_steering.run_analysis(data, out)

    auc_path = tmp_path / "auc.json"
    args = ["--data-dir", str(data), "--realistic-auc-difference", "--out", str(auc_path)]
    assert audit.main(args) == 0
    auc = json.loads(auc_path.read_bytes())
    assert [r["layer"] for r in auc["layers"]] == [18, 22]
    assert auc["bootstrap"]["resamples"] == 5000 and auc["bootstrap"]["seed"] == 42
    assert all(r["valid_resamples"] and r["difference"] is not None for r in auc["layers"])
    assert "privatefixture" not in auc_path.read_text() and "MAIN-" not in auc_path.read_text()
    with pytest.raises(SystemExit):
        audit.main(args)
    (private / "steering_gates.json").write_text("{}")
    with pytest.raises(ValueError, match="gate snapshot"):
        export.heldout_gate_scores(data)
