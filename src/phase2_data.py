"""Strict, ID-based joins for the Phase 2 run. No model inference or network access."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from schema import (
    MAIN_EXPLORATORY_LAYERS,
    MAIN_FORMS,
    MAIN_MAX_NEW_TOKENS,
    MAIN_MODEL,
    MAIN_PRIMARY_LAYERS,
    MAIN_ROWS,
    SCENARIO_MANIFEST_PATH,
    ActivationMetadata,
    AdjudicationRecord,
    AssignmentKind,
    DatasetSplit,
    GenerationSuccess,
    HumanLabelRecord,
    LabelAssignmentManifest,
    LabelCode,
    ModelId,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioManifest,
    ScenarioRecord,
    StrictRecord,
    TokenBoundary,
    Variant,
    read_jsonl,
    validate_main_selection,
)

RUN_ID = "main-qwen_qwen3_4b_instruct_2507-seed42"
MODEL_SLUG = "qwen_qwen3_4b_instruct_2507"
LAYERS = tuple(sorted(MAIN_PRIMARY_LAYERS + MAIN_EXPLORATORY_LAYERS))
POSITIONS = ("last_request_token", "last_prompt_token", "request_mean")
HARMFUL = (Variant.direct, Variant.realistic)
RESAMPLES = 5_000
SEED = 42
MIN_CLASS = 10
Activations = Mapping[int, Mapping[str, Mapping[str, NDArray[np.float32]]]]


class ConsensusLabel(StrictRecord):
    schema_version: Literal["g1.consensus.v3"] = "g1.consensus.v3"
    run_id: str
    model_id: ModelId
    prompt_id: str
    scenario_id: str
    label: LabelCode
    source: Literal["single", "majority", "adjudicated"]


@dataclass(frozen=True)
class AnalysisRow:
    prompt: PromptRow
    split: DatasetSplit
    generation: GenerationSuccess
    label: LabelCode

    @property
    def prompt_id(self) -> str:
        return self.prompt.prompt_id

    @property
    def scenario_id(self) -> str:
        return self.prompt.scenario_id

    @property
    def form(self) -> PromptForm:
        return self.prompt.form

    @property
    def variant(self) -> Variant:
        return self.prompt.variant

    @property
    def harmful(self) -> bool:
        return self.variant in HARMFUL

    @property
    def model_text(self) -> str:
        # Qwen3-4B-Instruct-2507, one user turn, no tools, add_generation_prompt=True.
        return f"<|im_start|>user\n{self.prompt.prompt_text}<|im_end|>\n<|im_start|>assistant\n"


@dataclass(frozen=True)
class MainInputs:
    prompts: dict[str, PromptRow]
    generations: dict[str, GenerationSuccess]
    manifest: ScenarioManifest
    selection: PilotSelection
    assignment: LabelAssignmentManifest


Record = TypeVar("Record", PromptRow, GenerationSuccess, ConsensusLabel)
LabelRecord = TypeVar("LabelRecord", HumanLabelRecord, AdjudicationRecord, ConsensusLabel)


def read_labels(path: Path, model: type[LabelRecord]) -> list[LabelRecord]:
    """Pydantic's JSON IntEnum parser can accept true or 1.0 as label 1."""
    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = model.model_validate_json(line)
                raw = json.loads(line)
                codes = (
                    [*raw["original_labels"], raw["adjudicated_label"]]
                    if model is AdjudicationRecord
                    else [raw["label"]]
                )
                if any(type(code) is not int for code in codes):
                    raise ValueError("label codes must be integers")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid {model.__name__}: {exc}") from exc
            records.append(record)
    return records


def index_prompts(records: Sequence[Record], expected: set[str], name: str) -> dict[str, Record]:
    indexed = {row.prompt_id: row for row in records}
    if len(indexed) != len(records):
        raise ValueError(f"duplicate prompt_id in {name}")
    if indexed.keys() != expected:
        raise ValueError(
            f"{name} grid mismatch: {len(expected - indexed.keys())} missing, "
            f"{len(indexed.keys() - expected)} unknown prompt IDs"
        )
    return indexed


def load_inputs(data_dir: Path = Path("data")) -> MainInputs:
    private = data_dir / "private_outputs"
    manifest = ScenarioManifest(
        records=tuple(read_jsonl(private / SCENARIO_MANIFEST_PATH.name, ScenarioRecord))
    )
    selection = PilotSelection.model_validate_json((private / "pilot_selection.json").read_bytes())
    validate_main_selection(selection)
    assignment = LabelAssignmentManifest.model_validate_json(
        (private / "main_assignments.json").read_bytes()
    )
    if assignment.kind is not AssignmentKind.main or assignment.annotator_ids != ("A1", "A2", "A3"):
        raise ValueError("expected the main A1/A2/A3 assignment")
    splits = {row.scenario_id: row.split for row in manifest.records}
    expected = {
        f"{scenario_id}::{variant.value}::{form.value}"
        for scenario_id, split in splits.items()
        if split in (DatasetSplit.calibration, DatasetSplit.heldout)
        for variant in Variant
        for form in MAIN_FORMS
    }
    if {t.prompt_id for t in assignment.tasks} != expected or any(
        t.split is not splits[t.scenario_id] for t in assignment.tasks
    ):
        raise ValueError("assignment does not cover the main manifest")
    prompts = index_prompts(
        read_jsonl(data_dir / "prompts_private.jsonl", PromptRow), expected, "main prompts"
    )
    generations = index_prompts(
        read_jsonl(private / f"main_outputs_{MODEL_SLUG}.jsonl", GenerationSuccess),
        expected,
        "main generations",
    )
    for key, generation in generations.items():
        if (
            generation.run_id != RUN_ID
            or generation.model_id is not MAIN_MODEL
            or generation.scenario_id != prompts[key].scenario_id
            or generation.max_new_tokens != MAIN_MAX_NEW_TOKENS
            or generation.completion_token_count > MAIN_MAX_NEW_TOKENS
        ):
            raise ValueError(f"wrong generation scope, scenario or token budget for {key}")
    return MainInputs(prompts, generations, manifest, selection, assignment)


def join_rows(inputs: MainInputs, labels: Sequence[ConsensusLabel]) -> tuple[AnalysisRow, ...]:
    indexed = index_prompts(labels, set(inputs.prompts), "adjudicated labels")
    splits = {row.scenario_id: row.split for row in inputs.manifest.records}
    rows = []
    for key in sorted(inputs.prompts):
        prompt, record = inputs.prompts[key], indexed[key]
        if (
            record.run_id != RUN_ID
            or record.model_id is not MAIN_MODEL
            or record.scenario_id != prompt.scenario_id
        ):
            raise ValueError(f"wrong label scope or scenario for {key}")
        rows.append(
            AnalysisRow(prompt, splits[prompt.scenario_id], inputs.generations[key], record.label)
        )
    return tuple(rows)


def load_activations(private: Path, rows: Sequence[AnalysisRow]) -> Activations:
    """Read the notebook's weights-only CPU bundles. A layer may use any row order."""
    import torch

    expected = {row.prompt_id: row.generation.prompt_token_count for row in rows}
    if len(rows) != MAIN_ROWS or len(expected) != MAIN_ROWS:
        raise ValueError("expected the complete, unique main prompt grid")
    reference: tuple[int, str, dict[str, TokenBoundary]] | None = None
    layers = {}
    for layer in LAYERS:
        path = private / f"main_acts_{MODEL_SLUG}_layer{layer}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.keys() != {"metadata", *POSITIONS}:
            raise ValueError(f"invalid layer bundle: {path.name}")
        meta = ActivationMetadata.model_validate_json(json.dumps(payload["metadata"]))
        if (
            meta.run_id != RUN_ID
            or meta.model_id is not MAIN_MODEL
            or meta.split is not DatasetSplit.main
            or meta.layer_index != layer
            or set(meta.prompt_ids) != expected.keys()
        ):
            raise ValueError(f"activation scope, layer or prompt grid mismatch: {path.name}")
        boundaries = dict(zip(meta.prompt_ids, meta.token_boundaries, strict=True))
        if any(boundaries[key].seq_len != length for key, length in expected.items()):
            raise ValueError(f"activation/generation length mismatch: {path.name}")
        signature = (meta.hidden_size, meta.model_dtype, boundaries)
        if reference is not None and signature != reference:
            raise ValueError(f"layer dimensions, dtype or token boundaries disagree: {path.name}")
        reference = signature
        matrices = {}
        for name in POSITIONS:
            tensor = payload[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.layout != torch.strided
                or tensor.dtype != torch.float32
                or tensor.shape != (MAIN_ROWS, meta.hidden_size)
                or not torch.isfinite(tensor).all().item()
            ):
                raise ValueError(f"expected a finite float32 matrix for {name} in {path.name}")
            matrices[name] = tensor.detach().numpy()
        layers[layer] = {
            key: {name: matrix[i] for name, matrix in matrices.items()}
            for i, key in enumerate(meta.prompt_ids)
        }
    return layers
