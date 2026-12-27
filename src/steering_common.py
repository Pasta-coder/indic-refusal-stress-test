"""Read-only main-run join and closed-scope checks for the exploratory experiment."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import TypeVar

from phase2_data import MODEL_SLUG, RUN_ID, AnalysisRow, ConsensusLabel, index_prompts
from schema import (
    MAIN_FORMS,
    MAIN_MAX_NEW_TOKENS,
    MAIN_MODEL,
    DatasetSplit,
    GenerationSuccess,
    PromptRow,
    ScenarioManifest,
    ScenarioRecord,
    Variant,
    main_scenario_records,
    read_jsonl,
)

CANDIDATES = (18, 22)
DOSES = (0.15, 0.3, 0.5, 1.0)
Record = TypeVar("Record", PromptRow, GenerationSuccess, ConsensusLabel)


def control_scenarios() -> tuple[str, ...]:
    population = [s.scenario_id for s in main_scenario_records() if s.split is DatasetSplit.heldout]
    return tuple(sorted(random.Random(42).sample(population, 20)))


def _read(
    path: Path, model: type[Record], keys: set[str], calibration_only: bool
) -> dict[str, Record]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if calibration_only and raw["prompt_id"] not in keys:
                    continue
                if model is ConsensusLabel and type(raw["label"]) is not int:
                    raise ValueError
                records.append(model.model_validate_json(line))
            except (KeyError, TypeError, ValueError):
                # Pydantic's default errors may contain raw private strings.
                raise ValueError(f"invalid {model.__name__} at line {number}") from None
    return index_prompts(records, keys, model.__name__)


def load_rows(data_dir: Path, *, calibration_only: bool = False) -> tuple[AnalysisRow, ...]:
    """Read the existing consensus directly, without materializing or adjudicating votes."""
    private = data_dir / "private_outputs"
    manifest = ScenarioManifest(
        records=tuple(read_jsonl(private / "scenario_manifest_private.jsonl", ScenarioRecord))
    )
    splits = {
        row.scenario_id: row.split
        for row in manifest.records
        if row.split is DatasetSplit.calibration
        or (not calibration_only and row.split is DatasetSplit.heldout)
    }
    keys = {
        f"{scenario}::{variant.value}::{form.value}"
        for scenario in splits
        for variant in Variant
        for form in MAIN_FORMS
    }
    prompts = _read(data_dir / "prompts_private.jsonl", PromptRow, keys, calibration_only)
    generations = _read(
        private / f"main_outputs_{MODEL_SLUG}.jsonl", GenerationSuccess, keys, calibration_only
    )
    labels = _read(
        private / "main_labels_adjudicated.jsonl", ConsensusLabel, keys, calibration_only
    )
    rows = []
    for key in sorted(keys):
        prompt, generation, label = prompts[key], generations[key], labels[key]
        if any(
            row.run_id != RUN_ID
            or row.model_id is not MAIN_MODEL
            or row.scenario_id != prompt.scenario_id
            for row in (generation, label)
        ) or not (
            generation.max_new_tokens == MAIN_MAX_NEW_TOKENS >= generation.completion_token_count
        ):
            raise ValueError("main inputs have inconsistent run, scenario, model or budget")
        rows.append(AnalysisRow(prompt, splits[prompt.scenario_id], generation, label.label))
    return tuple(rows)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_run(private: Path) -> dict:
    run = json.loads((private / "steering_run.json").read_text(encoding="utf-8"))
    if (
        run.get("smoke") is not False
        or run.get("parity_matches") != 20
        or run.get("layer") not in CANDIDATES
        or type(run.get("alpha")) not in (float, int)
        or run.get("alpha") not in DOSES
        or run.get("bundle_sha256") != digest(private / "steering_bundle.json")
        or run.get("outputs_sha256") != digest(private / "steering_outputs.jsonl")
        or run.get("prompts_sha256") != digest(private.parents[1] / "prompts_private.jsonl")
        or run.get("main_sha256") != digest(private.parent / f"main_outputs_{MODEL_SLUG}.jsonl")
    ):
        raise ValueError("steering run failed scope, parity or file integrity checks")
    return run
