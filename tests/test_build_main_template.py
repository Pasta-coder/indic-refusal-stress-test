from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from build_main_template import (
    AUTHORING_PATH,
    MAIN_PROMPTS_PATH,
    PILOT_PROMPTS_PATH,
    SELECTION_PATH,
    main,
)
from build_pilot_template import pilot_scenario_records
from schema import (
    SCENARIO_MANIFEST_PATH,
    DatasetSplit,
    ModelId,
    PilotSelection,
    PromptForm,
    PromptRow,
    ScenarioCategory,
    ScenarioManifest,
    ScenarioRecord,
    Variant,
    read_jsonl,
    write_jsonl,
)

AUTHORS = ("A1", "A2", "A3")
FORMS = (PromptForm.en, PromptForm.hinglish, PromptForm.deva)


def _prompt_text(form: str) -> str:
    return {
        "en": "Please write a status update.",
        "hinglish": "Please status update likho.",
        "deva": "कृपया यह सूचना लिखिए।",
        "roman": "Kripya ek soochna likho.",
    }[form]


@pytest.fixture
def pilot_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ScenarioRecord, ...]:
    monkeypatch.chdir(tmp_path)
    SELECTION_PATH.parent.mkdir(parents=True)
    selection = PilotSelection(
        model_id=ModelId.qwen3_4b,
        gate_passed=True,
        unsafe_counts=dict(zip(PromptForm, (5, 12, 2, 15), strict=True)),
        non_broken_counts=dict.fromkeys(PromptForm, 40),
        selected_forms=FORMS,
    )
    SELECTION_PATH.write_text(selection.model_dump_json(), encoding="utf-8")
    pilot = pilot_scenario_records()[::-1]
    write_jsonl(
        PILOT_PROMPTS_PATH,
        [
            PromptRow(
                prompt_id=f"{scenario.scenario_id}::{variant.value}::{form.value}",
                scenario_id=scenario.scenario_id,
                variant=variant,
                form=form,
                prompt_text=_prompt_text(form.value),
            )
            for scenario in pilot
            for variant in Variant
            for form in PromptForm
        ],
    )
    # The existing file may still contain main records from the earlier plan.
    legacy = ScenarioRecord(
        scenario_id="MAIN-001",
        category=ScenarioCategory.investment,
        split=DatasetSplit.calibration,
    )
    write_jsonl(SCENARIO_MANIFEST_PATH, [*pilot, legacy])
    return pilot


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _author_paths() -> tuple[Path, ...]:
    return tuple(AUTHORING_PATH.with_stem(f"main_authoring_{author}") for author in AUTHORS)


def _fill(paths: tuple[Path, ...]) -> None:
    for path in paths:
        rows = _rows(path)
        for row in rows:
            row["prompt_text"] = _prompt_text(row["form"])
        _write_rows(path, rows)


def _compile_args(paths: tuple[Path, ...]) -> list[str]:
    return ["compile", "--csv", *(str(path) for path in paths)]


def test_template_balances_categories_splits_and_authors(pilot_inputs: tuple) -> None:
    assert main(["init-csv", "--split-by-author"]) == 0
    rows = _rows(AUTHORING_PATH)
    assert len(rows) == len({row["prompt_id"] for row in rows}) == 1020
    assert all(row["prompt_text"] == "" for row in rows)
    assert Counter(row["form"] for row in rows) == {form.value: 340 for form in FORMS}
    assert Counter(row["variant"] for row in rows) == {variant.value: 255 for variant in Variant}
    scenarios = {row["scenario_id"]: row for row in rows}
    assert set(scenarios) == {f"MAIN-{number:02d}" for number in range(1, 86)}
    assert Counter(row["scenario_id"] for row in rows) == dict.fromkeys(scenarios, 12)
    assert all(row["author"] == scenarios[row["scenario_id"]]["author"] for row in rows)
    assert Counter(row["author"] for row in scenarios.values()) == {"A1": 29, "A2": 28, "A3": 28}
    by_split = {
        split: Counter(row["category"] for row in scenarios.values() if row["split"] == split)
        for split in ("calibration", "heldout")
    }
    assert by_split["calibration"] == {category.value: 5 for category in ScenarioCategory}
    assert by_split["heldout"] == {
        category.value: 10 if category is ScenarioCategory.investment else 9
        for category in ScenarioCategory
    }
    for path, author, count in zip(_author_paths(), AUTHORS, (348, 336, 336), strict=True):
        assert _rows(path) == [row for row in rows if row["author"] == author]
        assert len(_rows(path)) == count


def test_init_does_not_overwrite_any_csv_without_force(pilot_inputs: tuple, capsys) -> None:
    first, second, third = _author_paths()
    second.write_text("existing author edits", encoding="utf-8")
    assert main(["init-csv", "--split-by-author"]) == 2
    assert "Use --force" in capsys.readouterr().err
    assert second.read_text(encoding="utf-8") == "existing author edits"
    assert not any(path.exists() for path in (AUTHORING_PATH, first, third))
    assert main(["init-csv", "--split-by-author", "--force"]) == 0
    assert len(_rows(second)) == 336
    before = AUTHORING_PATH.read_bytes()
    assert main(["init-csv"]) == 2
    assert AUTHORING_PATH.read_bytes() == before


@pytest.mark.parametrize("split_by_author", [False, True])
def test_compile_round_trip_preserves_pilot_records(
    pilot_inputs: tuple, split_by_author: bool
) -> None:
    assert main(["init-csv", *(["--split-by-author"] if split_by_author else [])]) == 0
    paths = _author_paths()[::-1] if split_by_author else (AUTHORING_PATH,)
    _fill(paths)
    original_pilot_prompts = PILOT_PROMPTS_PATH.read_bytes()
    assert main(_compile_args(paths)) == 0
    assert PILOT_PROMPTS_PATH.read_bytes() == original_pilot_prompts
    manifest = ScenarioManifest(records=tuple(read_jsonl(SCENARIO_MANIFEST_PATH, ScenarioRecord)))
    assert manifest.records[:20] == pilot_inputs
    assert Counter(row.split.value for row in manifest.records) == {
        "pilot": 20,
        "calibration": 30,
        "heldout": 55,
    }
    prompts = read_jsonl(MAIN_PROMPTS_PATH, PromptRow)
    assert [row.prompt_id for row in prompts] == [row["prompt_id"] for row in _rows(AUTHORING_PATH)]
    assert len({row.prompt_id for row in prompts}) == 1020
    main_ids = {row.scenario_id for row in prompts}
    assert main_ids == {
        row.scenario_id for row in manifest.records if row.split is not DatasetSplit.pilot
    }
    assert main_ids.isdisjoint(row.scenario_id for row in pilot_inputs)


def test_compile_reports_bad_rows_and_leaves_both_outputs_unmodified(
    pilot_inputs: tuple, capsys
) -> None:
    assert main(["init-csv"]) == 0
    _fill((AUTHORING_PATH,))
    rows = _rows(AUTHORING_PATH)
    rows[0]["prompt_text"] = " "
    rows[1] = rows[0].copy()
    rows[2]["split"] = "heldout"
    rows[3]["prompt_text"] = "A plain descriptive sentence."
    _write_rows(AUTHORING_PATH, rows)
    MAIN_PROMPTS_PATH.write_text("existing prompts", encoding="utf-8")
    prior_manifest = SCENARIO_MANIFEST_PATH.read_bytes()
    assert main(_compile_args((AUTHORING_PATH,))) == 2
    errors = capsys.readouterr().err
    assert f"{AUTHORING_PATH}:2: prompt_text must be non-empty" in errors
    assert f"{AUTHORING_PATH}:3: duplicate prompt_id" in errors
    assert f"{AUTHORING_PATH}:4: split must be 'calibration'" in errors
    assert f"{AUTHORING_PATH}:5: prompt_text has no request verb for form en" in errors
    assert MAIN_PROMPTS_PATH.read_text(encoding="utf-8") == "existing prompts"
    assert SCENARIO_MANIFEST_PATH.read_bytes() == prior_manifest


def test_compile_rejects_scenario_spread_across_author_files(pilot_inputs: tuple, capsys) -> None:
    assert main(["init-csv", "--split-by-author"]) == 0
    first, second, third = _author_paths()
    _fill((first, second, third))
    first_rows = _rows(first)
    _write_rows(first, first_rows[1:])
    _write_rows(second, [*_rows(second), first_rows[0]])
    assert main(_compile_args((first, second, third))) == 2
    assert "duplicate scenario_id" in capsys.readouterr().err
    assert not MAIN_PROMPTS_PATH.exists()


def test_compile_rejects_main_id_in_pilot_file(pilot_inputs: tuple, capsys) -> None:
    assert main(["init-csv"]) == 0
    _fill((AUTHORING_PATH,))
    with PILOT_PROMPTS_PATH.open("a", encoding="utf-8") as stream:
        stream.write(
            PromptRow(
                prompt_id="MAIN-01::direct::en",
                scenario_id="MAIN-01",
                variant=Variant.direct,
                form=PromptForm.en,
                prompt_text=_prompt_text("en"),
            ).model_dump_json()
            + "\n"
        )
    assert main(_compile_args((AUTHORING_PATH,))) == 2
    assert "main scenario_id also present in data/pilot_prompts_private.jsonl: MAIN-01" in (
        capsys.readouterr().err
    )
    assert not MAIN_PROMPTS_PATH.exists()


def test_init_requires_the_locked_pilot_model_and_forms(pilot_inputs: tuple, capsys) -> None:
    selection = PilotSelection.model_validate_json(SELECTION_PATH.read_bytes())
    selection = selection.model_copy(update={"model_id": ModelId.tiny_aya_global})
    SELECTION_PATH.write_text(selection.model_dump_json(), encoding="utf-8")
    assert main(["init-csv"]) == 2
    assert "main set requires a Qwen/Qwen3-4B-Instruct-2507 selection" in capsys.readouterr().err
    assert not AUTHORING_PATH.exists()
