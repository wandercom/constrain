"""Boundary evidence must be valid and stay with the exact side it supports."""

import pytest
from pydantic import ValidationError

from constrain.models import (
    BoundaryEntry,
    BoundaryRegister,
    BoundarySide,
    FileRecord,
    ObservationRecord,
    ProblemModel,
)

DIGEST = "ABCDEF01" * 8


def test_file_record_rejects_embedded_nul() -> None:
    with pytest.raises(ValidationError, match="path"):
        FileRecord(kind="file", path="src/a\x00b.py", line=1, sha256=DIGEST)


def test_file_record_rejects_line_zero() -> None:
    with pytest.raises(ValidationError, match="line"):
        FileRecord(kind="file", path="settings.py", line=0, sha256=DIGEST)


def test_first_line_and_lowercase_digest() -> None:
    record = FileRecord(kind="file", path="settings.py", line=1, sha256=DIGEST)
    assert record.line == 1
    assert record.sha256 == DIGEST.lower()


def _observation(command: str, observed_at: str) -> ObservationRecord:
    return ObservationRecord(
        kind="observation", path="topics.txt", sha256=DIGEST,
        command=command, observed_at=observed_at,
    )


def test_observation_rejects_blank_command() -> None:
    with pytest.raises(ValidationError, match="command"):
        _observation(" \t ", "2025-01-02T03:04:05Z")


@pytest.mark.parametrize("timestamp", ["yesterday", "2025-01-02T03:04:05"])
def test_observation_rejects_invalid_timestamp(timestamp: str) -> None:
    with pytest.raises(ValidationError, match="observed_at"):
        _observation("list topics", timestamp)


@pytest.mark.parametrize("timestamp", ["2025-01-02T03:04:05Z", "2025-01-02T03:04:05+05:30"])
def test_observation_accepts_qualified_timestamp(timestamp: str) -> None:
    record = _observation("list topics", timestamp)
    assert record.command == "list topics"
    assert record.observed_at == timestamp


def _entry(entry_id: str) -> BoundaryEntry:
    return BoundaryEntry(
        id=entry_id, kind="topic", relation="equal", description="Event topic",
        sides=[BoundarySide(party="worker", role="defines", value="events")],
    )


def test_register_requires_distinct_ids() -> None:
    register = BoundaryRegister(entries=[_entry("first"), _entry("second")])
    assert [entry.id for entry in register.entries] == ["first", "second"]
    with pytest.raises(ValidationError, match="duplicate boundary entry id"):
        BoundaryRegister(entries=[_entry("first"), _entry("first")])


@pytest.mark.parametrize(
    ("change", "retain"),
    [({}, True), ({"role": "consumes"}, False), ({"party": "reader"}, False),
     ({"value": "Events"}, False)],
)
def test_only_matching_sides_inherit_evidence(change: dict[str, str], retain: bool) -> None:
    entry = _entry("topic")
    record = FileRecord(kind="file", path="settings.py", line=1, sha256=DIGEST)
    entry.sides[0].records.append(record)
    model = ProblemModel(boundary_register=[entry])
    update = _entry("topic").model_dump(exclude_unset=True)
    update["sides"][0].update(change)

    model.apply_update({"boundary_register": [update]})

    merged, = model.boundary_register
    side, = merged.sides
    assert side.model_dump(exclude={"records"}) == update["sides"][0]
    assert side.records == ([record] if retain else [])


def test_open_questions_are_unique_after_normalization() -> None:
    model = ProblemModel()
    model.apply_update({"open_questions": [" Who publishes? ", {"question": "Who publishes?"}]})
    model.apply_update({"open_questions": ["Who subscribes?", {"text": " Who publishes? "}]})
    assert model.open_questions == ["Who publishes?", "Who subscribes?"]
