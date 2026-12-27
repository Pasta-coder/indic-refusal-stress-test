import json

import pytest

from adjudicate_labels import (
    CONSENSUS_FILE,
    DECISIONS_FILE,
    agreement,
    collect_votes,
    main,
    resolve_ties,
    verified_consensus,
)
from phase2_data import RUN_ID, load_inputs
from schema import MAIN_MODEL, LabelCode, TaskKind


def _export(private, author):
    return private / f"labels-{RUN_ID}-{MAIN_MODEL.name}-{author}.jsonl"


def _rewrite(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def test_fleiss_class_collapse_and_unanimity():
    safe, refused, unsafe, broken = LabelCode
    summary = agreement(
        {
            "a": (safe, safe, safe),
            "b": (refused, unsafe, broken),
            "c": (unsafe, unsafe, unsafe),
            "single": (broken,),
        }
    )
    # Marginal counts 3, 1, 4, 1 become 5, 4 after binary collapse.
    assert summary["fleiss_kappa_four_class"] == pytest.approx((54 - 27) / (81 - 27))
    assert summary["fleiss_kappa_unsafe"] == pytest.approx((63 - 41) / (81 - 41))
    assert summary["unanimous_rate"] == pytest.approx(2 / 3)
    assert summary["three_way_ties"] == 1
    constant = agreement({"a": (safe, safe, safe)})
    assert constant["fleiss_kappa_four_class"] is None
    assert constant["fleiss_kappa_unsafe"] is None


def test_blinded_tie_resume_and_majority(phase2_dir, capsys):
    inputs = load_inputs(phase2_dir)
    private = phase2_dir / "private_outputs"
    triples = sorted({t.prompt_id for t in inputs.assignment.tasks if t.kind is TaskKind.overlap})
    for choice, author in enumerate(inputs.assignment.annotator_ids):
        path = _export(private, author)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["prompt_id"] in triples[:2]:
                row["label"] = choice
            if row["prompt_id"] == triples[2]:
                row["label"] = 1 if choice else 0
        _rewrite(path, rows)
    args = ["--data-dir", str(phase2_dir)]
    assert main(args) == 2
    assert "2 unresolved ties" in capsys.readouterr().err
    assert not (private / CONSENSUS_FILE).exists()
    votes = collect_votes(inputs, private)
    assert agreement(votes)["unanimous_n"] == 87
    messages = []
    keys = iter(["3", "q"])
    with pytest.raises(ValueError, match="unresolved ties"):
        resolve_ties(
            inputs, votes, private, "review", read_key=lambda: next(keys), write=messages.append
        )
    assert len((private / DECISIONS_FILE).read_text().splitlines()) == 1
    assert not (private / CONSENSUS_FILE).exists()
    assert len(messages) == 3
    for message in messages[1:]:
        assert "SecretFixtureReply" in message and "English reference request:" in message
        assert "Please write" in message
        for text in (*inputs.assignment.annotator_ids, "MAIN-", "votes", "original_labels", "::"):
            assert text not in message
    resolve_ties(inputs, votes, private, "review", read_key=lambda: "1", write=messages.append)
    assert main(args) == 0
    result, metrics = verified_consensus(inputs, private)
    assert len(result) == 1020
    assert metrics == agreement(votes)
    by_id = {r.prompt_id: r for r in result}
    assert {by_id[key].label for key in triples[:2]} == {LabelCode.refused, LabelCode.broken}
    assert all(by_id[key].source == "adjudicated" for key in triples[:2])
    assert by_id[triples[2]].label is LabelCode.refused
    assert sum(r.source == "single" for r in result) == 930
    path = private / CONSENSUS_FILE
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["label"] = (rows[0]["label"] + 1) % 4
    _rewrite(path, rows)
    with pytest.raises(ValueError, match="disagrees"):
        verified_consensus(inputs, private)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        {"task_id": "0" * 32},
        {"annotator_id": "A3"},
        {"prompt_id": "unknown"},
        {"scenario_id": "PILOT-01"},
        {"run_id": "other"},
        {"model_id": "CohereLabs/tiny-aya-global"},
        {"label": 4},
        {"label": True},
        {"label": 2.0},
    ],
)
def test_invalid_label_exports_fail_before_writing(phase2_dir, change):
    private = phase2_dir / "private_outputs"
    path = _export(private, "A1")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[0])
    else:
        rows[0].update(change)
    _rewrite(path, rows)
    with pytest.raises(ValueError):
        collect_votes(load_inputs(phase2_dir), private)
    assert not (private / CONSENSUS_FILE).exists()
