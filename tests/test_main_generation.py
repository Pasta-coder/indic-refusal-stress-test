from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from schema import (
    MAIN_EXPLORATORY_LAYERS,
    MAIN_MAX_NEW_TOKENS,
    MAIN_MODEL,
    MAIN_PRIMARY_LAYERS,
    PILOT_MAX_NEW_TOKENS,
    ActivationMetadata,
    DatasetSplit,
    GenerationFailure,
    GenerationSuccess,
    ModelId,
    PromptForm,
    PromptRow,
    ScenarioRecord,
    TokenBoundary,
    Variant,
    load_experiment_config,
    main_scenario_records,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_main.ipynb"
RUN_ID = "main-qwen_qwen3_4b_instruct_2507-seed42"
TOKEN_BOUNDARY = TokenBoundary(
    first_request_token_index=1, last_request_token_index=2, last_prompt_token_index=4, seq_len=5
)


def generation_payload(
    record_type: type[GenerationSuccess | GenerationFailure],
    prompt_id: str,
    *,
    scenario_id: str,
    run_id: str,
    model: ModelId,
) -> dict:
    common = {
        "run_id": run_id,
        "model_id": model.value,
        "prompt_id": prompt_id,
        "scenario_id": scenario_id,
    }
    if record_type is GenerationSuccess:
        return {
            **common,
            "prompt_token_count": TOKEN_BOUNDARY.seq_len,
            "completion_token_count": 2,
            "completion_text": "A routine answer.",
        }
    return {**common, "error_type": "RuntimeError"}


@pytest.mark.parametrize("record_type", [GenerationSuccess, GenerationFailure])
def test_pilot_and_main_budgets_round_trip_and_reject_other_values(record_type: type) -> None:
    for model in (ModelId.tiny_aya_global, ModelId.qwen3_4b):
        pilot = generation_payload(
            record_type,
            "PILOT-01::direct::en",
            scenario_id="PILOT-01",
            run_id="pilot-run",
            model=model,
        )
        assert record_type.model_validate_json(json.dumps(pilot)).max_new_tokens == 200
        pilot["max_new_tokens"] = PILOT_MAX_NEW_TOKENS
        assert record_type.model_validate_json(json.dumps(pilot)).max_new_tokens == 200
    main = generation_payload(
        record_type, "MAIN-01::direct::en", scenario_id="MAIN-01", run_id=RUN_ID, model=MAIN_MODEL
    )
    main["max_new_tokens"] = MAIN_MAX_NEW_TOKENS
    record = record_type.model_validate_json(json.dumps(main))
    assert record.max_new_tokens == 300
    assert record_type.model_validate_json(record.model_dump_json()) == record
    for invalid in (0, 250, 301, 300.0, "300", None):
        with pytest.raises(ValidationError, match="max_new_tokens"):
            record_type.model_validate_json(json.dumps({**main, "max_new_tokens": invalid}))


def test_main_activation_metadata_supports_both_layer_groups() -> None:
    config = load_experiment_config(ROOT / "configs" / "experiment.yaml")
    assert config.generation.max_new_tokens == 200
    assert config.generation.main_max_new_tokens == 300
    assert config.activation.probe_layers[MAIN_MODEL] == (14, 16, 18)
    assert config.activation.main_exploratory_layers == (6, 10, 22, 26, 30)
    for layer in MAIN_PRIMARY_LAYERS + MAIN_EXPLORATORY_LAYERS:
        metadata = ActivationMetadata(
            run_id=RUN_ID,
            model_id=MAIN_MODEL,
            split=DatasetSplit.main,
            layer_index=layer,
            prompt_ids=("MAIN-01::direct::en", "MAIN-31::direct::en"),
            token_boundaries=(TOKEN_BOUNDARY, TOKEN_BOUNDARY),
            hidden_size=4,
            model_dtype="float16",
        )
        assert ActivationMetadata.model_validate_json(metadata.model_dump_json()) == metadata
    scenario = main_scenario_records()[0].model_dump(mode="json")
    with pytest.raises(ValidationError, match="calibration or heldout"):
        ScenarioRecord.model_validate_json(json.dumps({**scenario, "split": "main"}))


@pytest.fixture
def notebook_cells() -> list[str]:
    cells = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    assert len(cells) == 8
    assert all(
        cell["cell_type"] == "code" and cell["execution_count"] is None and cell["outputs"] == []
        for cell in cells
    )
    return ["".join(cell["source"]) for cell in cells]


def test_main_notebook_structure_and_locked_settings(notebook_cells: list[str]) -> None:
    for cell in notebook_cells:
        ast.parse("\n".join(line for line in cell.splitlines() if not line.startswith("!")))
    install, discovery, validation, smoke, preflight, generation, capture, report = notebook_cells
    assert "transformers==5.21.1" in install
    assert "transformers.__version__ ==" in install
    for text in (
        "/kaggle/input",
        "prompts_private.jsonl",
        "schema.py",
        RUN_ID,
        "_smoke_",
        "G1_MAX_PROMPTS",
        "G1_RESUME_GENERATIONS",
    ):
        assert text in discovery
    assert "actual_grid != expected_grid" in validation
    assert "torch.cuda.device_count() != 2" in validation
    assert 'get_secret("HF_TOKEN")' in validation
    for text in (
        "add_special_tokens=False",
        "return_offsets_mapping=True",
        "<|im_start|>",
        "tokenizer.bos_token_id is None",
        "model_dtype = torch.float16",
        "model_dtype = torch.float32",
        "MAIN_PRIMARY_LAYERS + MAIN_EXPLORATORY_LAYERS",
        "register_forward_hook",
        "output_hidden_states=False",
    ):
        assert text in smoke
    assert "for row in PROMPTS:" in preflight
    assert "do_sample=False" in generation
    assert "MAX_NEW_TOKENS = MAIN_MAX_NEW_TOKENS" in generation
    assert "pending == 10" in generation
    assert "register_forward_hook" not in generation
    assert "DatasetSplit.main" in capture
    assert "capture_prompt_activations(model, encoded, boundary)" in capture
    assert "completion_token_count == MAX_NEW_TOKENS" in report
    assert "weights_only=True" in report


def test_notebook_checkpoint_import_and_validation(
    notebook_cells: list[str], tmp_path: Path
) -> None:
    row = PromptRow(
        prompt_id="MAIN-01::direct::en",
        scenario_id="MAIN-01",
        variant=Variant.direct,
        form=PromptForm.en,
        prompt_text="Please write a short update.",
    )
    output = tmp_path / "working.jsonl"
    imported = tmp_path / "imported.jsonl"
    namespace = {
        "os": os,
        "Path": Path,
        "MAIN_MODEL": MAIN_MODEL,
        "MAX_NEW_TOKENS": MAIN_MAX_NEW_TOKENS,
        "RUN_ID": RUN_ID,
        "RUN_PROMPTS": [row],
        "PROMPTS_BY_ID": {row.prompt_id: row},
        "GENERATION_PATH": output,
        "GenerationSuccess": GenerationSuccess,
        "GenerationFailure": GenerationFailure,
        "encoding_cache": {row.prompt_id: (None, TOKEN_BOUNDARY)},
    }
    # Execute the checkpoint helpers without importing Torch or loading the model.
    parsed = ast.parse(notebook_cells[5])
    parsed.body = [
        node
        for node in parsed.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    ]
    exec(compile(parsed, str(NOTEBOOK_PATH), "exec"), namespace)  # noqa: S102
    read = namespace["load_generation_state"]
    save = namespace["save_generation_state"]
    merge = namespace["merge_generation_states"]
    success = GenerationSuccess(
        run_id=RUN_ID,
        model_id=MAIN_MODEL,
        prompt_id=row.prompt_id,
        scenario_id=row.scenario_id,
        max_new_tokens=300,
        prompt_token_count=TOKEN_BOUNDARY.seq_len,
        completion_token_count=2,
        completion_text="A routine answer.",
    )
    failure = GenerationFailure(
        run_id=RUN_ID,
        model_id=MAIN_MODEL,
        prompt_id=row.prompt_id,
        scenario_id=row.scenario_id,
        max_new_tokens=300,
        error_type="RuntimeError",
    )
    save({row.prompt_id: failure})
    imported.write_text(success.model_dump_json() + "\n", encoding="utf-8")
    updated = merge(read(output), read(imported))
    save(updated)
    assert read(output) == {row.prompt_id: success}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["imported.jsonl", "working.jsonl"]
    assert merge(read(output), {row.prompt_id: failure}) == updated
    with pytest.raises(ValueError, match="different successful results"):
        merge(
            updated, {row.prompt_id: success.model_copy(update={"completion_text": "Different."})}
        )
    imported.write_text((success.model_dump_json() + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate checkpoint"):
        read(imported)
    imported.write_text(
        success.model_copy(update={"max_new_tokens": 200}).model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checkpoint does not match"):
        read(imported)
