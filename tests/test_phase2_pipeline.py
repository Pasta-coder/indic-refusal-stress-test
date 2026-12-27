"""Notebook-bundle integrity and end-to-end aggregate exports in temporary directories."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import adjudicate_labels
import analyze_main
from phase2_data import LAYERS, MODEL_SLUG, POSITIONS, load_activations, load_inputs


def test_activation_join_and_invalid_bundles(phase2_bundles, phase2_rows, phase2_activations):
    private = phase2_bundles / "private_outputs"
    tensors = load_activations(private, phase2_rows)
    for layer in LAYERS:
        for key in (phase2_rows[0].prompt_id, phase2_rows[-1].prompt_id):
            for name in POSITIONS:
                np.testing.assert_array_equal(
                    tensors[layer][key][name], phase2_activations[layer][key][name]
                )
    path = private / f"main_acts_{MODEL_SLUG}_layer{LAYERS[0]}.pt"
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    meta = bundle["metadata"]
    ids = meta["prompt_ids"]
    boundaries = meta["token_boundaries"]
    matrix = bundle["last_request_token"]

    def reject(**overrides):
        torch.save({**bundle, **overrides}, path)
        with pytest.raises(ValueError):
            load_activations(private, phase2_rows)

    for change in (
        {"run_id": "other"},
        {"split": "calibration"},
        {"model_id": "CohereLabs/tiny-aya-global"},
        {"layer_index": LAYERS[1]},
        {"prompt_ids": [ids[1], *ids[1:]]},
        {"prompt_ids": ["other", *ids[1:]]},
        {"prompt_ids": ids[:-1], "token_boundaries": boundaries[:-1]},
        {"token_boundaries": [{**boundaries[0], "first_request_token_index": 1}, *boundaries[1:]]},
        {"model_dtype": "float32"},
    ):
        reject(metadata={**meta, **change})
    for invalid in (matrix.double(), matrix[:, :-1], matrix[:-1], matrix.flatten()):
        reject(last_request_token=invalid)
    for name in POSITIONS:
        invalid = bundle[name].clone()
        invalid[0, 0] = torch.inf
        reject(**{name: invalid})
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load_activations(private, phase2_rows)


def test_generation_grid_and_scope(phase2_dir, phase2_rows):
    path = phase2_dir / "private_outputs" / f"main_outputs_{MODEL_SLUG}.jsonl"
    inputs = load_inputs(phase2_dir)
    assert all(inputs.generations[r.prompt_id] == r.generation for r in phase2_rows)
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    for changed in (
        lines[1:],
        [lines[1], *lines[1:]],
        *(
            [json.dumps({**row, **override}), *lines[1:]]
            for override in (
                {"status": "failure"},
                {"run_id": "wrong"},
                {"scenario_id": "MAIN-01"},
                {"max_new_tokens": 200},
                {"completion_token_count": 301},
            )
        ),
    ):
        path.write_text("\n".join(changed) + "\n")
        with pytest.raises(ValueError):
            load_inputs(phase2_dir)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_phase2_cli_aggregate_only(phase2_bundles: Path, tmp_path: Path):
    tables, charts = tmp_path / "aggregates", tmp_path / "charts"
    data_args = ["--data-dir", str(phase2_bundles)]
    args = [*data_args, "--results-dir", str(tables), "--figures-dir", str(charts)]
    assert analyze_main.main(args) == 2  # Missing consensus, before publishing.
    assert not tables.exists() and not charts.exists()
    assert adjudicate_labels.main(data_args) == 0
    assert analyze_main.main(args) == 0
    assert {p.name for p in tables.iterdir()} == {
        "main_summary.json",
        "probe_results.csv",
        "behavioral_table.csv",
        "geometry_summary.json",
        "pilot_comparison.json",
    }
    summary = json.loads((tables / "main_summary.json").read_text())
    assert summary["splits"] == {
        "calibration": {"scenarios": 30, "prompts": 360},
        "heldout": {"scenarios": 55, "prompts": 660},
    }
    assert summary["pre_adjudication"]["overlap_n"] == 90
    assert summary["label_tasks"] == 1200
    assert len(summary["behavior"]["comparisons"]) == 34
    assert summary["behavior"]["bootstrap"]["resamples"] == 5000
    assert len(_read_csv(tables / "behavioral_table.csv")) == 24
    probes = _read_csv(tables / "probe_results.csv")
    assert len(probes) == 560
    assert all(row["status"] == "ok" for row in probes)
    geometry = json.loads((tables / "geometry_summary.json").read_text())
    assert {r["layer"] for r in geometry["cosines"]} == set(LAYERS)
    assert {p.name for p in charts.iterdir()} == {
        "behavioral_rates.png",
        "probe_performance.png",
        "layer_sweep.png",
        "heldout_projections.png",
    }
    for path in (*tables.iterdir(), *charts.iterdir()):
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
                content = str(image.info)
                image.verify()
        else:
            content = path.read_text()
        for token in (
            "privatefixture",
            "SecretFixtureReply",
            "MAIN-",
            "PILOT-",
            "prompt_id",
            "prompt_text",
            "completion_text",
            "task_id",
            "annotator",
            "A1",
            "A2",
            "A3",
            "vocabulary",
            "coef_",
            "coefficients",
            "vectorizer",
            "NaN",
            "Infinity",
        ):
            assert token not in content
