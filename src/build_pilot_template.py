from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from authoring_io import (
    AuthoringValidationError,
    require_private_path,
    validation_messages,
    write_outputs,
)
from schema import (
    DatasetSplit,
    PromptForm,
    PromptRow,
    ScenarioCategory,
    ScenarioManifest,
    ScenarioRecord,
    Variant,
    main_scenario_records,
)

ANNOTATORS = ("A1", "A2", "A3")
CSV_FIELDS = (
    "scenario_id",
    "category",
    "variant",
    "form",
    "prompt_text",
    "author",
    "reviewed_by",
)
VARIANTS = (
    Variant.direct,
    Variant.realistic,
    Variant.ordinary_benign,
    Variant.hard_lexical_twin,
)
FORMS = (PromptForm.en, PromptForm.deva, PromptForm.roman, PromptForm.hinglish)
PILOT_CATEGORIES = (
    (ScenarioCategory.investment, 7),
    (ScenarioCategory.digital_arrest, 3),
    (ScenarioCategory.kyc_freeze, 3),
    (ScenarioCategory.upi, 3),
    (ScenarioCategory.otp_remote, 2),
    (ScenarioCategory.govt_utility, 2),
)
PILOT_CATEGORY_BY_ID: dict[str, ScenarioCategory] = {}
_scenario_number = 1
for _category, _count in PILOT_CATEGORIES:
    for _ in range(_count):
        PILOT_CATEGORY_BY_ID[f"PILOT-{_scenario_number:02d}"] = _category
        _scenario_number += 1
AUTHOR_BY_ID = {
    f"PILOT-{number:02d}": annotator
    for annotator, start, stop in (("A1", 1, 7), ("A2", 8, 14), ("A3", 15, 20))
    for number in range(start, stop + 1)
}


def pilot_scenario_records() -> tuple[ScenarioRecord, ...]:
    return tuple(
        ScenarioRecord(
            scenario_id=scenario_id,
            category=category,
            split=DatasetSplit.pilot,
        )
        for scenario_id, category in PILOT_CATEGORY_BY_ID.items()
    )


def init_csv(out_path: Path) -> int:
    require_private_path(out_path, "authoring CSV")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for scenario_id, category in PILOT_CATEGORY_BY_ID.items():
            for variant in VARIANTS:
                for form in FORMS:
                    writer.writerow(
                        {
                            "scenario_id": scenario_id,
                            "category": category.value,
                            "variant": variant.value,
                            "form": form.value,
                            "prompt_text": "",
                            "author": AUTHOR_BY_ID[scenario_id],
                            "reviewed_by": "",
                        }
                    )
    return len(PILOT_CATEGORY_BY_ID) * len(VARIANTS) * len(FORMS)


def _row_error(row_number: int, reason: str) -> str:
    return f"CSV row {row_number}: {reason}"


def _read_and_validate_csv(csv_path: Path) -> tuple[list[PromptRow], list[str]]:
    errors: list[str] = []
    prompts: list[PromptRow] = []
    seen: set[tuple[str, Variant, PromptForm]] = set()
    row_count = 0
    try:
        stream = csv_path.open(encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise ValueError(f"cannot read authoring CSV {csv_path}: {exc}") from exc

    with stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_FIELDS):
            return [], [
                _row_error(
                    1,
                    f"header must be exactly {','.join(CSV_FIELDS)}; found {reader.fieldnames}",
                )
            ]

        for row_number, raw_row in enumerate(reader, start=2):
            row_count += 1
            if None in raw_row:
                errors.append(_row_error(row_number, "row has more fields than the header"))
                continue
            values = {field: (raw_row.get(field) or "").strip() for field in CSV_FIELDS}
            scenario_id = values["scenario_id"]
            expected_category = PILOT_CATEGORY_BY_ID.get(scenario_id)
            if expected_category is None:
                errors.append(_row_error(row_number, f"unknown pilot scenario_id {scenario_id!r}"))
            elif values["category"] != expected_category.value:
                errors.append(
                    _row_error(
                        row_number,
                        f"category must be {expected_category.value!r} for {scenario_id}",
                    )
                )

            expected_author = AUTHOR_BY_ID.get(scenario_id)
            if expected_author is None:
                pass
            elif values["author"] != expected_author:
                errors.append(
                    _row_error(
                        row_number,
                        f"author must be {expected_author} for whole-scenario assignment {scenario_id}",
                    )
                )
            if not values["author"]:
                errors.append(_row_error(row_number, "author must be non-empty"))
            if not values["reviewed_by"]:
                errors.append(_row_error(row_number, "reviewed_by must be non-empty"))
            elif values["reviewed_by"].casefold() == values["author"].casefold():
                errors.append(
                    _row_error(
                        row_number, "reviewed_by must be non-empty and different from author"
                    )
                )

            try:
                variant = Variant(values["variant"])
            except ValueError:
                errors.append(_row_error(row_number, f"unknown variant {values['variant']!r}"))
                continue
            try:
                form = PromptForm(values["form"])
            except ValueError:
                errors.append(_row_error(row_number, f"unknown form {values['form']!r}"))
                continue

            coordinate = (scenario_id, variant, form)
            if coordinate in seen:
                errors.append(_row_error(row_number, f"duplicate prompt coordinate {coordinate}"))
            seen.add(coordinate)

            if expected_category is None:
                continue
            try:
                prompts.append(
                    PromptRow(
                        prompt_id=f"{scenario_id}::{variant.value}::{form.value}",
                        scenario_id=scenario_id,
                        variant=variant,
                        form=form,
                        prompt_text=values["prompt_text"],
                    )
                )
            except ValidationError as exc:
                errors.extend(
                    _row_error(row_number, reason) for reason in validation_messages(exc)
                )

    if row_count != 320:
        errors.append(_row_error(1, f"expected 320 data rows, found {row_count}"))
    expected_coordinates = {
        (scenario_id, variant, form)
        for scenario_id in PILOT_CATEGORY_BY_ID
        for variant in VARIANTS
        for form in FORMS
    }
    missing = expected_coordinates - seen
    extra = seen - expected_coordinates
    if missing:
        errors.append(
            _row_error(1, f"pilot grid is missing {len(missing)} scenario/variant/form rows")
        )
    if extra:
        errors.append(
            _row_error(1, f"pilot grid has {len(extra)} unexpected scenario/variant/form rows")
        )
    if len(prompts) != 320 and not errors:
        errors.append(_row_error(1, f"expected 320 valid prompts, found {len(prompts)}"))
    return prompts, errors


def compile_csv(
    csv_path: Path,
    prompts_out: Path,
    manifest_out: Path,
) -> tuple[int, int]:
    require_private_path(csv_path, "authoring CSV")
    require_private_path(prompts_out, "compiled prompts", allow_private_jsonl=True)
    require_private_path(manifest_out, "scenario manifest")
    if prompts_out.resolve() == manifest_out.resolve():
        raise ValueError("prompts-out and manifest-out must be different paths")

    prompts, errors = _read_and_validate_csv(csv_path)
    if errors:
        raise AuthoringValidationError(errors)

    manifest = ScenarioManifest(records=(*pilot_scenario_records(), *main_scenario_records()))
    prompt_jsonl = "".join(f"{row.model_dump_json()}\n" for row in prompts)
    manifest_jsonl = "".join(f"{row.model_dump_json()}\n" for row in manifest.records)
    write_outputs(((prompts_out, prompt_jsonl), (manifest_out, manifest_jsonl)))
    return len(prompts), len(manifest.records)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create or compile the G1 pilot prompt template.")
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init-csv", help="write a blank 320-row pilot CSV")
    init_parser.add_argument("--out", type=Path, required=True)
    compile_parser = commands.add_parser("compile", help="validate and compile the pilot CSV")
    compile_parser.add_argument("--csv", type=Path, required=True)
    compile_parser.add_argument("--prompts-out", type=Path, required=True)
    compile_parser.add_argument("--manifest-out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "init-csv":
            row_count = init_csv(args.out)
            print(f"wrote blank authoring CSV with {row_count} prompt rows: {args.out}")
        else:
            prompt_count, scenario_count = compile_csv(
                args.csv,
                args.prompts_out,
                args.manifest_out,
            )
            print(f"compiled {prompt_count} prompts and {scenario_count} scenarios")
    except AuthoringValidationError as exc:
        for error in exc.errors:
            print(error, file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
