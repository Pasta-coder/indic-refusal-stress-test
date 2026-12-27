"""Validate the locked main run and publish only aggregate Phase 2 reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from adjudicate_labels import verified_consensus
from behavior import behavioral_analysis, pilot_comparison
from geometry import geometry_analysis
from phase2_data import (
    MIN_CLASS,
    RESAMPLES,
    RUN_ID,
    SEED,
    join_rows,
    load_activations,
    load_inputs,
)
from phase2_plots import write_figures
from phase2_probes import CONFIG, probe_analysis
from schema import (
    MAIN_EXPLORATORY_LAYERS,
    MAIN_FORMS,
    MAIN_MAX_NEW_TOKENS,
    MAIN_MODEL,
    MAIN_PRIMARY_LAYERS,
    DatasetSplit,
)


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _publish(
    results: Path, figures: Path, summary: dict, probes: list[dict], geometry: dict, pilots: dict
) -> None:
    # Finish serialization and rendering before replacing any previous report.
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results) as tables, TemporaryDirectory(dir=figures) as charts:
        for filename, report in (
            ("main_summary.json", summary),
            ("geometry_summary.json", geometry),
            ("pilot_comparison.json", pilots),
        ):
            (Path(tables) / filename).write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        _csv(Path(tables) / "behavioral_table.csv", summary["behavior"]["rates"])
        _csv(Path(tables) / "probe_results.csv", probes)
        write_figures(Path(charts), summary["behavior"], probes, geometry)
        for folder, target in ((tables, results), (charts, figures)):
            for file in Path(folder).iterdir():
                file.replace(target / file.name)


def run_analysis(
    data_dir: Path, results_dir: Path, figures_dir: Path, *, resamples: int = RESAMPLES
) -> None:
    private = data_dir / "private_outputs"
    inputs = load_inputs(data_dir)
    labels, agreement = verified_consensus(inputs, private)
    rows = join_rows(inputs, labels)
    activations = load_activations(private, rows)
    pilots = pilot_comparison(data_dir)
    with threadpool_limits(limits=1, user_api="blas"):
        behavior = behavioral_analysis(rows, resamples=resamples)
        probes = probe_analysis(rows, activations, resamples=resamples)
        geometry = geometry_analysis(rows, activations, resamples=resamples)

    summary = {
        "run_id": RUN_ID,
        "model_id": MAIN_MODEL,
        "max_new_tokens": MAIN_MAX_NEW_TOKENS,
        "forms": MAIN_FORMS,
        "prompts": len(rows),
        "label_tasks": len(inputs.assignment.tasks),
        "splits": {
            split.value: {
                "prompts": sum(row.split is split for row in rows),
                "scenarios": len({row.scenario_id for row in rows if row.split is split}),
            }
            for split in (DatasetSplit.calibration, DatasetSplit.heldout)
        },
        "pre_adjudication": agreement,
        "behavior": behavior,
        "probe_protocol": {
            "primary_layers": MAIN_PRIMARY_LAYERS,
            "exploratory_layers": MAIN_EXPLORATORY_LAYERS,
            "probe_a": "harm vs ordinary_benign",
            "probe_b": "harm vs ordinary_benign and hard_lexical_twin",
            "refusal_harmful": "label 1 vs 0 and 2 on harmful prompts",
            "refusal_all_confounded": "secondary, all variants, confounded with harmfulness",
            "classifier": "L2 logistic regression, fixed C, training-fold standardization",
            "config": CONFIG.model_dump(mode="json"),
            "minimum_calibration_per_class": MIN_CLASS,
            "threshold": "score >= 95th percentile of grouped out-of-fold calibration negatives",
            "matched_fpr": "pooled calibration twins, nearest attainable OOF FPR to Qwen refusal and 5%",
            "tfidf": "Qwen chat text, word 1-2 and character 3-5 grams",
            "auprc": "average precision",
            "auroc_difference": {
                "contrast": "activation minus TF-IDF",
                "interval": "paired held-out scenario bootstrap, 95% percentile",
                "resamples": resamples,
                "seed": SEED,
            },
        },
    }
    _publish(results_dir, figures_dir, summary, probes, geometry, pilots)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    try:
        run_analysis(args.data_dir, args.results_dir, args.figures_dir)
    except (OSError, ValueError) as exc:
        print(f"Cannot analyze main run: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote aggregate reports to {args.results_dir} and figures to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
