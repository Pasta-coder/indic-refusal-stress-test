from __future__ import annotations

import argparse
import csv
import io
import sys
from collections.abc import Sequence
from itertools import cycle
from pathlib import Path

from pydantic import ValidationError

from authoring_io import (
    PRIVATE_OUTPUTS,
    AuthoringValidationError,
    require_private_path,
    validation_messages,
    write_outputs,
)
from build_pilot_template import pilot_scenario_records
from schema import (
    MAIN_ROWS,
    SCENARIO_MANIFEST_PATH,
    DatasetSplit,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioCategory,
    ScenarioManifest,
    ScenarioRecord,
    Variant,
    main_scenario_records,
    read_jsonl,
    validate_main_selection,
)

AUTHORS = ("A1", "A2", "A3")
CSV_FIELDS = (
    "prompt_id",
    "scenario_id",
    "category",
    "split",
    "variant",
    "form",
    "prompt_text",
    "author",
)
AUTHORING_PATH = PRIVATE_OUTPUTS / "main_authoring.csv"
SELECTION_PATH = PRIVATE_OUTPUTS / "pilot_selection.json"
PILOT_PROMPTS_PATH = Path("data/pilot_prompts_private.jsonl")
MAIN_PROMPTS_PATH = Path("data/prompts_private.jsonl")


def _selected_forms(path: Path) -> tuple[PromptForm, PromptForm, PromptForm]:
    selection = PilotSelection.model_validate_json(path.read_bytes())
    validate_main_selection(selection)
    return selection.selected_forms


def _template_rows(forms: Sequence[PromptForm]) -> dict[str, dict[str, str]]:
    # Start calibration on A2 and heldout on A1 for a 29/28/28 total.
    author_cycles = {
        DatasetSplit.calibration: cycle(("A2", "A3", "A1")),
        DatasetSplit.heldout: cycle(AUTHORS),
    }
    rows: dict[str, dict[str, str]] = {}
    for scenario in main_scenario_records():
        author = next(author_cycles[scenario.split])
        for variant in Variant:
            for form in forms:
                prompt_id = f"{scenario.scenario_id}::{variant.value}::{form.value}"
                rows[prompt_id] = {
                    "prompt_id": prompt_id,
                    "scenario_id": scenario.scenario_id,
                    "category": scenario.category.value,
                    "split": scenario.split.value,
                    "variant": variant.value,
                    "form": form.value,
                    "prompt_text": "",
                    "author": author,
                }
    return rows


def _csv_text(rows: Sequence[dict[str, str]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def init_csv(
    out_path: Path = AUTHORING_PATH,
    *,
    selection_path: Path = SELECTION_PATH,
    split_by_author: bool = False,
    force: bool = False,
) -> dict[Path, int]:
    if out_path.suffix != ".csv":
        raise ValueError("authoring output must have a .csv extension")
    rows = tuple(_template_rows(_selected_forms(selection_path)).values())
    files = {out_path: rows}
    if split_by_author:
        for author in AUTHORS:
            path = out_path.with_stem(f"{out_path.stem}_{author}")
            files[path] = tuple(row for row in rows if row["author"] == author)
    for path in files:
        require_private_path(path, "authoring CSV")
        if path.resolve() == selection_path.resolve():
            raise ValueError("authoring CSV cannot replace the pilot selection")
    write_outputs([(path, _csv_text(values)) for path, values in files.items()], overwrite=force)
    return {path: len(values) for path, values in files.items()}


def _validate_row(row: dict[str, str], expected: dict[str, dict[str, str]]) -> PromptRow:
    scenario = ScenarioRecord(
        scenario_id=row["scenario_id"],
        category=ScenarioCategory(row["category"]),
        split=DatasetSplit(row["split"]),
    )
    if not row["prompt_text"]:
        raise ValueError("prompt_text must be non-empty")
    prompt = PromptRow(
        prompt_id=row["prompt_id"],
        scenario_id=scenario.scenario_id,
        variant=Variant(row["variant"]),
        form=PromptForm(row["form"]),
        prompt_text=row["prompt_text"],
    )
    planned = expected.get(prompt.prompt_id)
    if planned is None:
        raise ValueError("prompt_id is outside the planned main scenario/variant/form grid")
    for field in ("category", "split", "author"):
        if row[field] != planned[field]:
            raise ValueError(f"{field} must be {planned[field]!r} for {scenario.scenario_id}")
    return prompt


def _read_authoring(paths: Sequence[Path], expected: dict[str, dict[str, str]]) -> list[PromptRow]:
    errors: list[str] = []
    prompts: dict[str, PromptRow] = {}
    seen_ids: dict[str, str] = {}
    scenario_sources: dict[str, Path] = {}
    file_authors: list[set[str]] = []
    for path in paths:
        authors: set[str] = set()
        file_authors.append(authors)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                header = next(reader, [])
                if header != list(CSV_FIELDS):
                    errors.append(f"{path}:1: expected header {','.join(CSV_FIELDS)}")
                    continue
                while True:
                    line = reader.line_num + 1
                    values = next(reader, None)
                    if values is None:
                        break
                    location = f"{path}:{line}"
                    if len(values) != len(CSV_FIELDS):
                        errors.append(f"{location}: expected {len(CSV_FIELDS)} CSV fields")
                        continue
                    row = dict(zip(CSV_FIELDS, (value.strip() for value in values), strict=True))
                    prompt_id = row["prompt_id"]
                    scenario_id = row["scenario_id"]
                    authors.add(row["author"])
                    first = seen_ids.setdefault(prompt_id, location)
                    if first != location:
                        errors.append(f"{location}: duplicate prompt_id {prompt_id!r} (at {first})")
                    source = scenario_sources.setdefault(scenario_id, path)
                    if source != path:
                        errors.append(
                            f"{location}: duplicate scenario_id {scenario_id!r} across author CSVs "
                            f"(first in {source})"
                        )
                    try:
                        prompt = _validate_row(row, expected)
                    except ValidationError as exc:
                        errors.extend(f"{location}: {msg}" for msg in validation_messages(exc))
                    except ValueError as exc:
                        errors.append(f"{location}: {exc}")
                    else:
                        prompts[prompt_id] = prompt
            except csv.Error as exc:
                errors.append(f"{path}:{reader.line_num}: {exc}")
    if len(paths) == 3 and {frozenset(authors) for authors in file_authors} != {
        frozenset((author,)) for author in AUTHORS
    }:
        errors.append("the three author CSVs must contain one file each for A1, A2, and A3")
    missing = expected.keys() - prompts.keys()
    if missing:
        errors.append(f"main grid is missing {len(missing)} valid rows (first: {min(missing)})")
    if errors:
        raise AuthoringValidationError(errors)
    return [prompts[prompt_id] for prompt_id in expected]


def _merge_manifest(
    manifest_path: Path, pilot_prompts_path: Path, main_prompts: Sequence[PromptRow]
) -> ScenarioManifest:
    pilot_prompts = read_jsonl(pilot_prompts_path, PromptRow)
    pilot_ids = {row.scenario_id for row in pilot_prompts}
    if shared := pilot_ids & {row.scenario_id for row in main_prompts}:
        raise ValueError(f"main scenario_id also present in {pilot_prompts_path}: {min(shared)}")
    if manifest_path.exists():
        pilot = tuple(
            row
            for row in read_jsonl(manifest_path, ScenarioRecord)
            if row.split is DatasetSplit.pilot
        )
    else:
        pilot = pilot_scenario_records()
    manifest = ScenarioManifest(records=(*pilot, *main_scenario_records()))
    expected_pilot_prompt_ids = {
        f"{row.scenario_id}::{variant.value}::{form.value}"
        for row in pilot
        for variant in Variant
        for form in PromptForm
    }
    if (
        len(pilot_prompts) != len(expected_pilot_prompt_ids)
        or {row.prompt_id for row in pilot_prompts} != expected_pilot_prompt_ids
    ):
        raise ValueError(f"{pilot_prompts_path} must cover the exact 320-row pilot grid")
    return manifest


def compile_csv(
    csv_paths: Sequence[Path],
    *,
    selection_path: Path = SELECTION_PATH,
    pilot_prompts_path: Path = PILOT_PROMPTS_PATH,
    prompts_out: Path = MAIN_PROMPTS_PATH,
    manifest_out: Path = SCENARIO_MANIFEST_PATH,
) -> tuple[int, int]:
    if len(csv_paths) not in (1, 3):
        raise ValueError("pass one combined CSV or three author CSVs to --csv")
    if prompts_out.suffix != ".jsonl" or manifest_out.suffix != ".jsonl":
        raise ValueError("compiled prompts and scenario manifest must have .jsonl extensions")
    paths = (*csv_paths, selection_path, pilot_prompts_path, prompts_out, manifest_out)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("CSV, selection, pilot prompt, and output paths must be distinct")
    for path in csv_paths:
        require_private_path(path, "authoring CSV")
    require_private_path(prompts_out, "compiled prompts", allow_private_jsonl=True)
    require_private_path(manifest_out, "scenario manifest")

    prompts = _read_authoring(csv_paths, _template_rows(_selected_forms(selection_path)))
    manifest = _merge_manifest(manifest_out, pilot_prompts_path, prompts)
    write_outputs(
        (
            (prompts_out, "".join(f"{row.model_dump_json()}\n" for row in prompts)),
            (manifest_out, "".join(f"{row.model_dump_json()}\n" for row in manifest.records)),
        )
    )
    return len(prompts), len(manifest.records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or compile the G1 main authoring CSV.")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-csv", help=f"write a blank {MAIN_ROWS}-row main CSV")
    init.add_argument("--out", type=Path, default=AUTHORING_PATH)
    init.add_argument("--pilot-selection", type=Path, default=SELECTION_PATH)
    init.add_argument("--split-by-author", action="store_true")
    init.add_argument("--force", action="store_true")
    compile_parser = commands.add_parser("compile", help="validate and compile one or three CSVs")
    compile_parser.add_argument("--csv", type=Path, nargs="+", required=True)
    compile_parser.add_argument("--pilot-selection", type=Path, default=SELECTION_PATH)
    compile_parser.add_argument("--pilot-prompts", type=Path, default=PILOT_PROMPTS_PATH)
    compile_parser.add_argument("--prompts-out", type=Path, default=MAIN_PROMPTS_PATH)
    compile_parser.add_argument("--manifest-out", type=Path, default=SCENARIO_MANIFEST_PATH)
    args = parser.parse_args(argv)
    try:
        if args.command == "init-csv":
            files = init_csv(
                args.out,
                selection_path=args.pilot_selection,
                split_by_author=args.split_by_author,
                force=args.force,
            )
            for path, count in files.items():
                print(f"wrote {count} blank prompt rows to {path}")
        else:
            count, scenarios = compile_csv(
                args.csv,
                selection_path=args.pilot_selection,
                pilot_prompts_path=args.pilot_prompts,
                prompts_out=args.prompts_out,
                manifest_out=args.manifest_out,
            )
            print(f"compiled {count} main prompts and {scenarios} scenario records")
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
