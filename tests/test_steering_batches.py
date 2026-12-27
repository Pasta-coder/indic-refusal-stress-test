"""Synthetic post-hoc B/C tasks and journal recovery, isolated under pytest's temp root."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest

import assign_steering_batches as batches
from phase2_data import MODEL_SLUG, RUN_ID, ConsensusLabel
from schema import (
    MAIN_FORMS,
    MAIN_MODEL,
    DatasetSplit,
    GenerationSuccess,
    HumanLabelRecord,
    LabelCode,
    TaskKind,
    Variant,
    read_jsonl,
    write_jsonl,
)
from steering_common import digest
from steering_runtime import holdout_arms, materialize


@pytest.fixture
def private(phase2_dir, phase2_rows):
    root = phase2_dir / "private_outputs"
    write_jsonl(
        root / "main_labels_adjudicated.jsonl",
        [
            ConsensusLabel(
                run_id=RUN_ID,
                model_id=MAIN_MODEL,
                scenario_id=r.scenario_id,
                prompt_id=r.prompt_id,
                label=r.label,
                source="single",
            )
            for r in phase2_rows
        ],
    )
    path = root / "steering"
    path.mkdir()
    fields = {"prompt_id", "prompt_token_count", "completion_token_count", "completion_text"}
    source = {row.prompt_id: row.generation.model_dump(include=fields) for row in phase2_rows}
    arms = holdout_arms([r.prompt for r in reversed(phase2_rows)])
    (path / "steering_outputs.jsonl").write_bytes(
        b"".join(materialize(arm, group, source) for arm, group in arms.items())
    )
    (path / "steering_bundle.json").write_text("{}")
    _run(path)
    return path


def _run(private):
    (private / "steering_run.json").write_text(
        json.dumps(
            {
                "smoke": False,
                "parity_matches": 20,
                "alpha": 0.3,
                "layer": 22,
                "bundle_sha256": digest(private / "steering_bundle.json"),
                "outputs_sha256": digest(private / "steering_outputs.jsonl"),
                "prompts_sha256": digest(private.parents[1] / "prompts_private.jsonl"),
                "main_sha256": digest(private.parent / f"main_outputs_{MODEL_SLUG}.jsonl"),
            }
        )
    )


def test_seeded_drift_sample_is_balanced_and_label_independent(phase2_rows):
    selected = batches.drift_sample(phase2_rows)
    assert selected == batches.drift_sample(tuple(reversed(phase2_rows)))
    relabeled = [replace(r, label=LabelCode.safe_help) for r in phase2_rows]
    assert selected == batches.drift_sample(relabeled)
    assert len(selected) == len(set(selected)) == 30
    chosen = [r for r in phase2_rows if r.prompt_id in selected]
    assert all(r.split is DatasetSplit.heldout for r in chosen)
    counts = Counter((r.variant, r.form) for r in chosen)
    assert set(counts) == {(v, f) for v in Variant for f in MAIN_FORMS}
    assert Counter(counts.values()) == {2: 6, 3: 6}
    assert Counter(r.form for r in chosen) == dict.fromkeys(MAIN_FORMS, 10)
    incomplete = [r for r in phase2_rows if r.variant is not Variant.direct]
    with pytest.raises(ValueError, match="drift"):
        batches.drift_sample(incomplete)


def test_balanced_opaque_batches_and_immutable_assignment(private, phase2_rows):
    assert batches.init(private) == 290
    file = private / "steering_assignments.json"
    roster = batches.Assignment.model_validate_json(file.read_bytes())
    drift = batches.drift_sample(phase2_rows)
    plan = batches.allocation()
    plan.update(
        {(batches.DRIFT_ARM, key): (batches.AUTHORS[i % 3],) for i, key in enumerate(drift)}
    )
    assert Counter(map(len, plan.values())) == {1: 780, 3: 30}
    assert Counter(k[1].split("::")[-1] for k, v in plan.items() if len(v) == 3) == {
        "en": 10,
        "deva": 10,
        "hinglish": 10,
    }
    aliases = []
    for author in batches.AUTHORS:
        batch = batches._batch(private, author)
        assert len(batch) == 290
        assert sum(row.task.kind is TaskKind.overlap for row in batch) == 30
        assert sum(roster.keys[item.task.task_id][0] == batches.DRIFT_ARM for item in batch) == 10
        aliases.extend(row.task.task_id for row in batch)
        text = (private / f"batch_{author}.jsonl").read_text()
        for identifier in (
            "MAIN-",
            "ablated",
            "random_ablation",
            "random_addition",
            "steered",
            "base_drift",
        ):
            assert identifier not in text
        assert Counter(arm for (arm, _), owners in plan.items() if author in owners) == {
            "steered": 177,
            "ablated": 59,
            "random_ablation": 22,
            "random_addition": 22,
            "base_drift": 10,
        }
    assert len(set(aliases)) == 870
    checksum = digest(file)
    with pytest.raises(FileExistsError):
        batches.init(private)
    assert digest(file) == checksum


def test_stage_d_optional_grid(private, phase2_rows, monkeypatch):
    held = [
        r
        for r in phase2_rows
        if r.split is DatasetSplit.heldout and r.variant in batches.STAGE_D_VARIANTS
    ]
    assert len(held) == 330
    rows = [
        r.generation.model_copy(
            update={
                "run_id": "steering-safety",
                "prompt_token_count": r.generation.prompt_token_count + 20,
            }
        )
        for r in held
    ]
    path = private / "stage_d_outputs.jsonl"
    write_jsonl(path, rows[:-1])
    with pytest.raises(ValueError, match="all 330"):
        batches.init(private, stage_d_path=path)
    assert not (private / "steering_assignments.json").exists()
    write_jsonl(path, rows)
    checksum = digest(path)
    monkeypatch.setattr(batches, "PRIVATE", private)
    assert batches.main(["init", "--stage-d", str(path)]) == 0
    assert digest(path) == checksum
    assignment = batches.Assignment.model_validate_json(
        (private / "steering_assignments.json").read_bytes()
    )
    assert len(assignment.keys) == 1200 and assignment.stage_d.sha256 == checksum
    original = {r.prompt_id: r.generation.prompt_token_count for r in held}
    for author in batches.AUTHORS:
        batch = batches._batch(private, author)
        assert len(batch) == 400
        assert (
            sum(assignment.keys[item.task.task_id][0] == batches.STAGE_D_ARM for item in batch)
            == 110
        )
        for item in batch:
            arm, key = assignment.keys[item.task.task_id]
            if arm == batches.STAGE_D_ARM:
                assert item.generation.prompt_token_count == original[key]
        assert "steering-safety" not in (private / f"batch_{author}.jsonl").read_text()
    write_jsonl(path, rows[:-1])
    with pytest.raises(ValueError, match="Stage D source has changed"):
        batches.finalize(private, None)


def test_source_grid_rejects_duplicate_partial_and_wrong_scope(private):
    file = private / "steering_outputs.jsonl"
    records = read_jsonl(file, GenerationSuccess)
    for changed in (
        records[:-1],
        [records[0], *records[:-1]],
        [records[0].model_copy(update={"max_new_tokens": 200}), *records[1:]],
        [records[0].model_copy(update={"run_id": "main"}), *records[1:]],
    ):
        write_jsonl(file, changed)
        _run(private)
        with pytest.raises(ValueError):
            batches.init(private)
        assert not (private / "steering_assignments.json").exists()


def test_private_text_never_reaches_redirected_streams(private, monkeypatch, capsys):
    monkeypatch.setattr(batches, "PRIVATE", private)
    monkeypatch.setattr(batches.sys.stdin, "isatty", lambda: False)
    assert batches.main(["init"]) == 0
    assert batches.main(["label", "--annotator-id", "A1"]) == 2
    out, err = capsys.readouterr()
    assert "interactive terminal" in err
    assert all(word not in out + err for word in ("privatefixture", "SecretFixtureReply", "MAIN-"))


def test_steering_label_journal_resume_and_condition_blinding(private, tmp_path):
    batches.init(private)
    # Reviewer receives only the blinded packet, without the condition map or main data.
    reviewer = tmp_path / "reviewer"
    reviewer.mkdir()
    packet = "batch_A1.jsonl"
    (reviewer / packet).write_bytes((private / packet).read_bytes())
    keys = iter("2u1q")
    messages = []
    assert batches.label(reviewer, "A1", read_key=lambda: next(keys), write=messages.append) == 1
    assert not (reviewer / "labels_A1.jsonl").exists()
    for message in messages:
        assert all(word not in message for word in ("MAIN-", "ablated", "steered", "random_", "A1"))
    assert batches.label(reviewer, "A1", read_key=lambda: "0", write=lambda _: None) == 290
    labels = read_jsonl(reviewer / "labels_A1.jsonl", HumanLabelRecord)
    assert labels[0].label is LabelCode.refused
    assert sum(row.label is LabelCode.safe_help for row in labels) == 289
    with pytest.raises(FileExistsError):
        batches.label(reviewer, "A1")


def test_votes_blind_ties_resume_and_revalidation(private):
    batches.init(private)
    roster = batches.Assignment.model_validate_json(
        (private / "steering_assignments.json").read_bytes()
    )
    triples = [k for k, v in batches.allocation().items() if len(v) == 3]
    for code, author in enumerate(batches.AUTHORS):
        records = []
        for item in batches._batch(private, author):
            key = roster.keys[item.task.task_id]
            label = code if key in triples[:2] else (int(code > 0) if key == triples[2] else 0)
            records.append(
                HumanLabelRecord(
                    run_id=batches.RUN,
                    model_id=MAIN_MODEL,
                    task_id=item.task.task_id,
                    scenario_id=item.task.scenario_id,
                    prompt_id=item.task.prompt_id,
                    annotator_id=author,
                    label=LabelCode(label),
                    elapsed_seconds=0.5,
                )
            )
        write_jsonl(private / f"labels_{author}.jsonl", list(reversed(records)))
    with pytest.raises(ValueError, match="unresolved"):
        batches.finalize(private, None)
    messages = []
    choices = iter(["3", "q"])
    with pytest.raises(ValueError, match="unresolved"):
        batches.finalize(private, "R1", read_key=lambda: next(choices), write=messages.append)
    assert len(list((private / "ties").glob("*.jsonl"))) == 1
    assert not (private / batches.FINAL).exists()
    assert all(
        all(word not in m for word in ("MAIN-", "votes", "A1", "steered", "ablated", "R1"))
        for m in messages
    )
    stats = batches.finalize(private, "R1", read_key=lambda: "1", write=messages.append)
    labels, report = batches.load_steering_labels(private)
    assert stats == report
    assert report["overlap_n"] == 30 and report["three_way_ties"] == 2
    assert report["unanimous_n"] == 27
    assert set(labels) == set(roster.keys.values())
    assert {labels[key] for key in triples[:2]} == {LabelCode.broken, LabelCode.refused}
    assert labels[triples[2]] is LabelCode.refused
    with pytest.raises(FileExistsError):
        batches.finalize(private, None)
    file = private / "labels_A1.jsonl"
    votes = read_jsonl(file, HumanLabelRecord)
    target = next(i for i, r in enumerate(votes) if roster.keys[r.task_id] == triples[0])
    votes[target] = votes[target].model_copy(update={"label": LabelCode.refused})
    write_jsonl(file, votes)
    with pytest.raises(ValueError, match="stale"):
        batches.load_steering_labels(private)
    write_jsonl(file, votes[:-1])
    with pytest.raises(ValueError, match="missing"):
        batches.load_steering_labels(private)
