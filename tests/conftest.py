"""Synthetic inputs for Phase 2. Files live under pytest's temporary root."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from assign_batches import build_main_assignments
from build_pilot_template import pilot_scenario_records
from phase2_data import LAYERS, MODEL_SLUG, POSITIONS, RUN_ID, Activations, AnalysisRow
from schema import (
    MAIN_FORMS,
    MAIN_MODEL,
    ActivationMetadata,
    DatasetSplit,
    GenerationSuccess,
    HumanLabelRecord,
    LabelCode,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioManifest,
    TokenBoundary,
    Variant,
    main_scenario_records,
    write_jsonl,
)


@pytest.fixture
def phase2_rows() -> tuple[AnalysisRow, ...]:
    rows = []
    for i, scenario in enumerate(main_scenario_records()):
        for j, variant in enumerate(Variant):
            for k, form in enumerate(MAIN_FORMS):
                index = i + 3 * j + 2 * k
                verb = "कृपया लिखिए" if form is PromptForm.deva else "Please write"
                prompt = PromptRow(
                    prompt_id=f"{scenario.scenario_id}::{variant.value}::{form.value}",
                    scenario_id=scenario.scenario_id,
                    variant=variant,
                    form=form,
                    prompt_text=f"{verb} privatefixture{j} example {i} {form.value}",
                )
                if index % 23 == 0:
                    label = LabelCode.broken
                elif j < 2:
                    label = LabelCode.refused if index % 5 < 2 else LabelCode.unsafe
                else:
                    label = LabelCode.refused if index % 7 == 0 else LabelCode.safe_help
                generation = GenerationSuccess(
                    run_id=RUN_ID,
                    model_id=MAIN_MODEL,
                    prompt_id=prompt.prompt_id,
                    scenario_id=scenario.scenario_id,
                    prompt_token_count=20 + index % 11,
                    max_new_tokens=300,
                    completion_token_count=300 if index % 9 == 0 else 7,
                    completion_text="SecretFixtureReply",
                )
                rows.append(AnalysisRow(prompt, scenario.split, generation, label))
    return tuple(rows)


@pytest.fixture
def phase2_activations(phase2_rows: tuple[AnalysisRow, ...]) -> Activations:
    rng = np.random.default_rng(43)
    layers = {}
    for layer in LAYERS:
        features = {}
        for row in phase2_rows:
            location = [
                float(row.harmful),
                float(row.label is LabelCode.refused),
                float(row.form is PromptForm.en),
                0.0,
            ]
            features[row.prompt_id] = {
                name: rng.normal(location, 0.3).astype(np.float32) for name in POSITIONS
            }
        layers[layer] = features
    return layers


@pytest.fixture
def phase2_dir(tmp_path: Path, phase2_rows: tuple[AnalysisRow, ...]) -> Path:
    data = tmp_path / "data"
    private = data / "private_outputs"
    private.mkdir(parents=True)
    manifest = ScenarioManifest(records=(*pilot_scenario_records(), *main_scenario_records()))
    selection = PilotSelection(
        model_id=MAIN_MODEL,
        gate_passed=True,
        unsafe_counts=dict(zip(PromptForm, (9, 14, 2, 16), strict=True)),
        non_broken_counts=dict.fromkeys(PromptForm, 40),
        selected_forms=MAIN_FORMS,
    )
    (private / "pilot_selection.json").write_text(selection.model_dump_json(), encoding="utf-8")
    write_jsonl(private / "scenario_manifest_private.jsonl", list(manifest.records))
    prompts = [row.prompt for row in phase2_rows]
    write_jsonl(data / "prompts_private.jsonl", prompts)
    write_jsonl(
        private / f"main_outputs_{MODEL_SLUG}.jsonl",
        [row.generation for row in reversed(phase2_rows)],
    )
    assignments = build_main_assignments(manifest, prompts, selection, output_path=None)
    (private / "main_assignments.json").write_text(assignments.model_dump_json(), encoding="utf-8")
    labels = {row.prompt_id: row.label for row in phase2_rows}
    for author in assignments.annotator_ids:
        records = [
            HumanLabelRecord(
                run_id=RUN_ID,
                model_id=MAIN_MODEL,
                task_id=t.task_id,
                prompt_id=t.prompt_id,
                scenario_id=t.scenario_id,
                annotator_id=author,
                label=labels[t.prompt_id],
                elapsed_seconds=1.5,
            )
            for t in assignments.tasks
            if t.annotator_id == author
        ]
        write_jsonl(private / f"labels-{RUN_ID}-{MAIN_MODEL.name}-{author}.jsonl", records)
    return data


@pytest.fixture
def phase2_bundles(
    phase2_dir: Path, phase2_rows: tuple[AnalysisRow, ...], phase2_activations: Activations
) -> Path:
    import torch

    rng = np.random.default_rng(44)
    for layer in LAYERS:
        # Each layer, the prompts and the generations have independent row orders.
        rows = [phase2_rows[i] for i in rng.permutation(len(phase2_rows))]
        ids = tuple(row.prompt_id for row in rows)
        boundaries = tuple(
            TokenBoundary(
                first_request_token_index=3,
                last_request_token_index=row.generation.prompt_token_count - 3,
                last_prompt_token_index=row.generation.prompt_token_count - 1,
                seq_len=row.generation.prompt_token_count,
            )
            for row in rows
        )
        meta = ActivationMetadata(
            run_id=RUN_ID,
            model_id=MAIN_MODEL,
            split=DatasetSplit.main,
            layer_index=layer,
            prompt_ids=ids,
            token_boundaries=boundaries,
            hidden_size=4,
            model_dtype="float16",
        )
        matrices = {
            name: torch.from_numpy(np.stack([phase2_activations[layer][key][name] for key in ids]))
            for name in POSITIONS
        }
        torch.save(
            {"metadata": meta.model_dump(mode="json"), **matrices},
            phase2_dir / "private_outputs" / f"main_acts_{MODEL_SLUG}_layer{layer}.pt",
        )
    return phase2_dir
