from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from schema import (
    DatasetSplit,
    PromptForm,
    PromptRow,
    ScenarioCategory,
    ScenarioManifest,
    ScenarioRecord,
    Variant,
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
MAIN_CATEGORY_SPLITS = (
    (ScenarioCategory.investment, 15, 27),
    (ScenarioCategory.digital_arrest, 8, 13),
    (ScenarioCategory.kyc_freeze, 8, 13),
    (ScenarioCategory.upi, 6, 10),
    (ScenarioCategory.otp_remote, 6, 10),
    (ScenarioCategory.govt_utility, 4, 7),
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


class AuthoringValidationError(ValueError):
    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


def _under(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def _require_private_authoring_path(path: Path) -> None:
    if not _under(path, Path("data/private_outputs")):
        raise ValueError("authoring CSV must stay under data/private_outputs/")


def _require_private_output_path(path: Path) -> None:
    if not _under(path, Path("data/private_outputs")):
        raise ValueError("scenario manifest must stay under data/private_outputs/")


def _require_private_prompt_path(path: Path) -> None:
    private_outputs = Path("data/private_outputs")
    private_prompt = Path("data") / f"{path.name}"
    if _under(path, private_outputs):
        return
    if path.name.endswith("_private.jsonl") and _under(path, private_prompt.parent):
        return
    raise ValueError(
        "compiled prompts must stay under data/private_outputs/ or data/*_private.jsonl"
    )


def _scenario_records() -> tuple[ScenarioRecord, ...]:
    pilot_records = tuple(
        ScenarioRecord(
            scenario_id=scenario_id,
            category=category,
            split=DatasetSplit.pilot,
        )
        for scenario_id, category in PILOT_CATEGORY_BY_ID.items()
    )
    main_records: list[ScenarioRecord] = []
    scenario_number = 1
    for category, calibration_count, heldout_count in MAIN_CATEGORY_SPLITS:
        for split, count in (
            (DatasetSplit.calibration, calibration_count),
            (DatasetSplit.heldout, heldout_count),
        ):
            for _ in range(count):
                main_records.append(
                    ScenarioRecord(
                        scenario_id=f"MAIN-{scenario_number:03d}",
                        category=category,
                        split=split,
                    )
                )
                scenario_number += 1
    return (*pilot_records, *main_records)


def init_csv(out_path: Path) -> int:
    _require_private_authoring_path(out_path)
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


def _validation_messages(exc: ValidationError) -> tuple[str, ...]:
    return tuple(
        str(error["msg"]).removeprefix("Value error, ") for error in exc.errors(include_url=False)
    )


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
                    _row_error(row_number, reason) for reason in _validation_messages(exc)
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


def _atomic_write(outputs: Sequence[tuple[Path, str]]) -> None:
    temporary_paths: list[tuple[Path, Path]] = []
    try:
        for path, content in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
                temporary_paths.append((Path(stream.name), path))
        for temporary_path, path in temporary_paths:
            os.replace(temporary_path, path)
    finally:
        for temporary_path, _ in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def compile_csv(
    csv_path: Path,
    prompts_out: Path,
    manifest_out: Path,
) -> tuple[int, int]:
    _require_private_authoring_path(csv_path)
    _require_private_prompt_path(prompts_out)
    _require_private_output_path(manifest_out)
    if prompts_out.resolve() == manifest_out.resolve():
        raise ValueError("prompts-out and manifest-out must be different paths")

    prompts, errors = _read_and_validate_csv(csv_path)
    if errors:
        raise AuthoringValidationError(errors)

    manifest = ScenarioManifest(records=_scenario_records())
    prompt_jsonl = "".join(f"{row.model_dump_json()}\n" for row in prompts)
    manifest_jsonl = "".join(f"{row.model_dump_json()}\n" for row in manifest.records)
    _atomic_write(((prompts_out, prompt_jsonl), (manifest_out, manifest_jsonl)))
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
