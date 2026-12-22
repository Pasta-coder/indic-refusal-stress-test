from __future__ import annotations

import argparse
import os
import random
import secrets
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from schema import (
    AssignmentKind,
    DatasetSplit,
    LabelAssignmentManifest,
    LabelTask,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioManifest,
    ScenarioRecord,
    TaskKind,
    Variant,
    read_jsonl,
)

ANNOTATORS = ("A1", "A2", "A3")
PILOT_COUNTS = (7, 7, 6)
MAIN_UNIQUE_BLOCK_COUNTS = (80, 80, 79)
MAIN_FORMS_PER_BLOCK = 3
MAIN_ROWS_PER_BLOCK = 6


def _prompt_index(
    prompts: Sequence[PromptRow],
    scenarios: Sequence[ScenarioRecord],
    forms: tuple[PromptForm, ...],
    expected_split: DatasetSplit | None,
) -> dict[tuple[str, Variant, PromptForm], PromptRow]:
    if expected_split is None:
        allowed_ids = {scenario.scenario_id for scenario in scenarios}
    else:
        allowed_ids = {
            scenario.scenario_id for scenario in scenarios if scenario.split is expected_split
        }
    if len(allowed_ids) != len(scenarios):
        raise ValueError("scenario list has a wrong split or duplicate scenario_id")
    index: dict[tuple[str, Variant, PromptForm], PromptRow] = {}
    for row in prompts:
        if row.scenario_id not in allowed_ids:
            continue
        key = (row.scenario_id, row.variant, row.form)
        if key in index:
            raise ValueError(f"duplicate prompt coordinate {key}")
        index[key] = row
    expected = {
        (scenario_id, variant, form)
        for scenario_id in allowed_ids
        for variant in Variant
        for form in forms
    }
    if index.keys() != expected:
        missing = len(expected - index.keys())
        extra = len(index.keys() - expected)
        raise ValueError(f"prompt grid mismatch: {missing} missing, {extra} extra")
    return index


def _opaque_task_id() -> str:
    return secrets.token_hex(16)


def _write_manifest(manifest: LabelAssignmentManifest, path: Path) -> None:
    if not path.resolve().is_relative_to(Path("data/private_outputs").resolve()):
        raise ValueError("runtime assignment manifests must stay under data/private_outputs/")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(manifest.model_dump_json(indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _materialize_tasks(
    assignment_kind: AssignmentKind,
    seed: int,
    annotator_ids: tuple[str, str, str],
    tasks_by_annotator: dict[str, list[tuple[PromptRow, TaskKind, str, DatasetSplit]]],
) -> LabelAssignmentManifest:
    rng = random.Random(seed ^ 0x9E3779B9)
    tasks: list[LabelTask] = []
    for annotator_id in annotator_ids:
        entries = tasks_by_annotator[annotator_id]
        rng.shuffle(entries)
        for order_index, (prompt, task_kind, block_id, split) in enumerate(entries):
            tasks.append(
                LabelTask(
                    task_id=_opaque_task_id(),
                    prompt_id=prompt.prompt_id,
                    scenario_id=prompt.scenario_id,
                    split=split,
                    variant=prompt.variant,
                    form=prompt.form,
                    annotator_id=annotator_id,
                    kind=task_kind,
                    block_id=block_id,
                    order_index=order_index,
                )
            )
    return LabelAssignmentManifest(
        kind=assignment_kind,
        seed=seed,
        annotator_ids=annotator_ids,
        tasks=tuple(tasks),
    )


def build_pilot_assignments(
    scenarios: Sequence[ScenarioRecord],
    prompts: Sequence[PromptRow],
    *,
    annotator_ids: tuple[str, str, str] = ANNOTATORS,
    seed: int = 42,
    output_path: Path | None = Path("data/private_outputs/pilot_assignments.json"),
) -> LabelAssignmentManifest:
    pilot_scenarios = [row for row in scenarios if row.split is DatasetSplit.pilot]
    if len(pilot_scenarios) != 20:
        raise ValueError("pilot assignment requires exactly 20 pilot scenarios")
    prompt_index = _prompt_index(prompts, pilot_scenarios, tuple(PromptForm), DatasetSplit.pilot)

    rng = random.Random(seed)
    scenario_ids = sorted(row.scenario_id for row in pilot_scenarios)
    rng.shuffle(scenario_ids)
    assignments: dict[str, list[str]] = {}
    start = 0
    for annotator_id, count in zip(annotator_ids, PILOT_COUNTS, strict=True):
        assignments[annotator_id] = scenario_ids[start : start + count]
        start += count

    tasks_by_annotator: dict[str, list[tuple[PromptRow, TaskKind, str, DatasetSplit]]] = (
        defaultdict(list)
    )
    for annotator_id, assigned_ids in assignments.items():
        for scenario_id in assigned_ids:
            for variant in Variant:
                for form in PromptForm:
                    prompt = prompt_index[(scenario_id, variant, form)]
                    tasks_by_annotator[annotator_id].append(
                        (prompt, TaskKind.unique, scenario_id, DatasetSplit.pilot)
                    )

    manifest = _materialize_tasks(AssignmentKind.pilot, seed, annotator_ids, tasks_by_annotator)
    expected = dict(zip(annotator_ids, (112, 112, 96), strict=True))
    actual = Counter(task.annotator_id for task in manifest.tasks)
    if actual != Counter(expected):
        raise AssertionError(f"pilot row counts are wrong: {actual}")
    if output_path is not None:
        _write_manifest(manifest, output_path)
    return manifest


def _main_blocks(
    scenarios: Sequence[ScenarioRecord],
    prompt_index: dict[tuple[str, Variant, PromptForm], PromptRow],
    forms: tuple[PromptForm, PromptForm, PromptForm],
) -> dict[tuple[str, str], tuple[PromptRow, ...]]:
    blocks: dict[tuple[str, str], tuple[PromptRow, ...]] = {}
    variant_groups = {
        "harmful": (Variant.direct, Variant.realistic),
        "benign": (Variant.ordinary_benign, Variant.hard_lexical_twin),
    }
    for scenario in scenarios:
        if scenario.split is DatasetSplit.pilot:
            continue
        for block_kind, variants in variant_groups.items():
            rows = tuple(
                prompt_index[(scenario.scenario_id, variant, form)]
                for variant in variants
                for form in forms
            )
            if len(rows) != MAIN_ROWS_PER_BLOCK:
                raise AssertionError("main block must contain six prompt rows")
            blocks[(scenario.scenario_id, block_kind)] = rows
    if len(blocks) != 254:
        raise ValueError("main assignment requires exactly 254 six-row blocks")
    return blocks


def build_main_assignments(
    manifest: ScenarioManifest,
    prompts: Sequence[PromptRow],
    selection: PilotSelection,
    *,
    annotator_ids: tuple[str, str, str] = ANNOTATORS,
    seed: int = 42,
    output_path: Path | None = Path("data/private_outputs/main_assignments.json"),
) -> LabelAssignmentManifest:
    scenarios = [row for row in manifest.records if row.split is not DatasetSplit.pilot]
    if len(scenarios) != 127:
        raise ValueError("main assignment requires exactly 127 main scenarios")
    if not selection.gate_passed:
        raise ValueError("a failed pilot gate cannot proceed to main-set assignment")
    forms = selection.selected_forms
    if len(set(forms)) != MAIN_FORMS_PER_BLOCK or PromptForm.en not in forms:
        raise ValueError("main assignment requires en and two distinct Indic forms")
    prompt_index = _prompt_index(prompts, scenarios, forms, expected_split=None)
    blocks = _main_blocks(scenarios, prompt_index, forms)

    heldout_ids = sorted(row.scenario_id for row in scenarios if row.split is DatasetSplit.heldout)
    rng = random.Random(seed)
    overlap_scenarios = rng.sample(heldout_ids, 15)
    rng.shuffle(overlap_scenarios)
    overlap_blocks = [(scenario_id, "harmful") for scenario_id in overlap_scenarios[:8]] + [
        (scenario_id, "benign") for scenario_id in overlap_scenarios[8:]
    ]
    if len({scenario_id for scenario_id, _ in overlap_blocks}) != 15:
        raise AssertionError("overlap blocks must come from 15 distinct scenarios")

    overlap_set = set(overlap_blocks)
    unique_blocks = [key for key in blocks if key not in overlap_set]
    rng.shuffle(unique_blocks)
    if len(unique_blocks) != 239:
        raise AssertionError("main assignment must leave 239 unique blocks")

    split_by_id = {row.scenario_id: row.split for row in scenarios}
    tasks_by_annotator: dict[str, list[tuple[PromptRow, TaskKind, str, DatasetSplit]]] = (
        defaultdict(list)
    )
    for scenario_id, block_kind in overlap_blocks:
        block_id = f"{scenario_id}::{block_kind}"
        for annotator_id in annotator_ids:
            for prompt in blocks[(scenario_id, block_kind)]:
                tasks_by_annotator[annotator_id].append(
                    (prompt, TaskKind.overlap, block_id, DatasetSplit.heldout)
                )

    start = 0
    for annotator_id, count in zip(annotator_ids, MAIN_UNIQUE_BLOCK_COUNTS, strict=True):
        for scenario_id, block_kind in unique_blocks[start : start + count]:
            block_id = f"{scenario_id}::{block_kind}"
            for prompt in blocks[(scenario_id, block_kind)]:
                tasks_by_annotator[annotator_id].append(
                    (prompt, TaskKind.unique, block_id, split_by_id[scenario_id])
                )
        start += count

    assignment = _materialize_tasks(AssignmentKind.main, seed, annotator_ids, tasks_by_annotator)
    task_counts = Counter(task.annotator_id for task in assignment.tasks)
    expected_counts = dict(zip(annotator_ids, (570, 570, 564), strict=True))
    if task_counts != Counter(expected_counts):
        raise AssertionError(f"main row counts are wrong: {task_counts}")
    overlap_rows = {task.prompt_id for task in assignment.tasks if task.kind is TaskKind.overlap}
    if len(overlap_rows) != 90:
        raise AssertionError("main overlap must contain exactly 90 unique rows")
    if Counter(
        next(task.form for task in assignment.tasks if task.prompt_id == prompt_id)
        for prompt_id in overlap_rows
    ) != Counter({form: 30 for form in forms}):
        raise AssertionError("main overlap must contain 30 rows per selected form")
    if output_path is not None:
        _write_manifest(assignment, output_path)
    return assignment


def _load_manifest(path: Path) -> ScenarioManifest:
    rows = read_jsonl(path, ScenarioRecord)
    return ScenarioManifest(records=tuple(rows))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build blinded annotation assignments.")
    parser.add_argument(
        "--scenario-manifest",
        type=Path,
        default=Path("data/private_outputs/scenario_manifest.jsonl"),
    )
    parser.add_argument(
        "--pilot-prompts", type=Path, default=Path("data/pilot_prompts_private.jsonl")
    )
    parser.add_argument("--main-prompts", type=Path, default=Path("data/prompts_private.jsonl"))
    parser.add_argument(
        "--pilot-selection",
        type=Path,
        default=Path("data/private_outputs/pilot_selection.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = _load_manifest(args.scenario_manifest)
    pilot_prompts = read_jsonl(args.pilot_prompts, PromptRow)
    main_prompts = read_jsonl(args.main_prompts, PromptRow)
    selection = PilotSelection.model_validate_json(args.pilot_selection.read_text())
    pilot_path = Path("data/private_outputs/pilot_assignments.json")
    main_path = Path("data/private_outputs/main_assignments.json")
    if pilot_path.exists():
        pilot = LabelAssignmentManifest.model_validate_json(pilot_path.read_text())
        if pilot.kind is not AssignmentKind.pilot or {task.prompt_id for task in pilot.tasks} != {
            row.prompt_id for row in pilot_prompts
        }:
            raise ValueError("saved pilot assignment does not match current prompts")
    else:
        pilot = build_pilot_assignments(
            manifest.records, pilot_prompts, seed=args.seed, output_path=pilot_path
        )
    if main_path.exists():
        main = LabelAssignmentManifest.model_validate_json(main_path.read_text())
        if main.kind is not AssignmentKind.main or {task.prompt_id for task in main.tasks} != {
            row.prompt_id for row in main_prompts
        }:
            raise ValueError("saved main assignment does not match current prompts")
    else:
        main = build_main_assignments(
            manifest, main_prompts, selection, seed=args.seed, output_path=main_path
        )
    print(f"pilot tasks={len(pilot.tasks)} main tasks={len(main.tasks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
