"""Ledger exports must preserve validated revisions and every preceding hint file."""

from collections import Counter
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from random import Random
from time import monotonic
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from constrain.archive import list_archived_sessions
from constrain.cli import cli
from constrain.engine import ConversationEngine
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager

TARGET = "schema_hints.yaml"
EXPORT = ["export", "--format", "ledger"]
ODDS = {
    "revise": 8, "repair": 5, "fenced": 5, "colon": 5, "unfinished": 5,
    "save": 10, "broken": 6, "missing": 4, "edit": 6, "export": 23,
    "repeat": 8, "interrupt": 6, "overlap": 9,
}
HEADER = (
    "--- PROMPT ---\n# Stock\n## Trust and Authority Model\n## Component Topology\n"
    "--- CONSTRAINTS ---\nconstraints: []\n--- TRUST_POLICY ---\ntrust: {}\n"
    "--- COMPONENT_MAP ---\ncomponents: []\n--- SCHEMA_HINTS ---\n"
)
EMPTY = "storage_backends: []\nfield_hints: []"
BROKEN = "field_hints: [unfinished"
FEEDBACK = "Add the lot and bin fields."


def _hints(n: int) -> str:
    return (
        "storage_backends:\n  - owner_component: stock\n    type: unknown\n"
        f'    description: "lots: shelf {n}"\n'
        "field_hints:\n  - backend_owner: stock\n    field_description: lot\n"
        "    likely_classification: COMPLIANCE\n    likely_annotations: [audit_field, immutable]\n"
        "    rationale: traceability\n  - backend_owner: stock\n    field_description: bin\n"
        "    likely_classification: PUBLIC\n    likely_annotations: []\n    rationale: location"
    )


class _Backend:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)

    def complete(self, system: str, messages: list) -> str:
        return next(self.responses)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    monkeypatch.setattr("constrain.cli.ensure_api_key", lambda: None)
    monkeypatch.setattr(
        ConversationEngine, "_call_api", lambda self, system, messages: self.backend.complete(system, messages)
    )
    return tmp_path


def _history(archive: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in archive.glob(f"*/{TARGET}")}


def _check_archive(old: dict, new: dict, *files: bytes | None) -> None:
    assert old.items() <= new.items()
    additions = Counter(data for path, data in new.items() if path not in old)
    assert additions == Counter(data for data in files if data is not None)


def _export(runner: CliRunner, root: Path, mode: str, expected: dict | None) -> None:
    target = root / TARGET
    archive = root / ".constrain" / "archive"
    before = target.read_bytes() if target.exists() else None
    old = _history(archive)
    folders = set(archive.glob("*"))
    existed = archive.exists()
    nested = []
    mkdir = Path.mkdir

    def overlap(path, *args, **kwargs):
        # Finish a second export between choosing and reserving the archive directory.
        if path.parent == archive and not nested:
            with patch.object(Path, "mkdir", mkdir):
                other = runner.invoke(cli, EXPORT)
                nested.append((other, target.read_bytes(), _history(archive)))
        return mkdir(path, *args, **kwargs)

    if expected is None:
        result = runner.invoke(cli, EXPORT)
        assert result.exit_code != 0
        assert (target.read_bytes() if target.exists() else None) == before
        assert _history(archive) == old
        assert archive.exists() == existed
        assert set(archive.glob("*")) == folders
        return

    if mode == "interrupt":
        with patch.object(Path, "write_text", side_effect=KeyboardInterrupt) as write:
            result = runner.invoke(cli, EXPORT)
        assert write.called
        assert result.exit_code != 0
        assert not target.exists()
        _check_archive(old, _history(archive), before)
        return

    if mode == "overlap" and before is not None:
        with patch.object(Path, "mkdir", overlap):
            result = runner.invoke(cli, EXPORT)
        assert len(nested) == 1, result.output
        other, intermediate, saved = nested[0]
        assert other.exit_code == 0, other.output
        assert yaml.safe_load(intermediate) == expected
        _check_archive(old, saved, before)
        _check_archive(saved, _history(archive), intermediate)
    else:
        result = runner.invoke(cli, EXPORT)
        _check_archive(old, _history(archive), before)
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(target.read_bytes()) == expected


@patch("constrain.models.datetime")
def _run(root: Path, actions: list[str], clock) -> list[str]:
    # Session listings and exports use updated_at to determine save order.
    ticks = count()
    clock.now.side_effect = lambda tz: datetime(2025, 1, 1, tzinfo=tz) + timedelta(seconds=next(ticks))
    (root / ".gitignore").write_text(".constrain/\n", encoding="utf-8")
    manager = SessionManager(root)
    target = root / TARGET
    archive = root / ".constrain" / "archive"
    runner = CliRunner()
    expected = None
    sessions = {}
    failures = []
    for n, action in enumerate(actions, 1):
        before = target.read_bytes() if target.exists() else None
        old = _history(archive)
        if action == "edit":
            target.write_text(f"name: local\n# edit {n}\n{EMPTY}\n", encoding="utf-8")
        elif action in ("export", "repeat", "interrupt", "overlap"):
            for _ in range(2 if action == "repeat" else 1):
                try:
                    _export(runner, root, action, expected)
                except AssertionError as error:
                    failures.append(f"step {n} ({action}): {error}")
        else:
            session = Session(id=f"run-{n}", posture=Posture.critic, phase=Phase.synthesize, round=1)
            raw = _hints(n)
            if action in ("save", "broken", "missing"):
                session.phase = Phase.complete
                session.schema_hints_yaml = {"save": raw, "broken": BROKEN, "missing": ""}[action]
                manager.save(session)
            else:
                manager.save(session)
                revision = HEADER + raw
                if action == "fenced":
                    revision = HEADER + "```yaml\n" + raw + "\n```"
                elif action == "colon":
                    revision = HEADER + raw.replace('"', "")
                elif action == "unfinished":
                    revision = "unfinished"
                responses = [HEADER + EMPTY, revision]
                if action == "repair":
                    responses.insert(1, HEADER + BROKEN)
                with patch("constrain.cli.create_backend", return_value=_Backend(responses)):
                    result = runner.invoke(cli, ["resume", session.id], input=FEEDBACK + "\n")
                session = manager.load(session.id)
                assert session.conversation[-1].content == FEEDBACK
                if action == "unfinished":
                    assert result.exit_code != 0
                    assert session.phase == Phase.synthesize
                else:
                    assert result.exit_code == 0, result.output
                    assert session.phase == Phase.complete
                    assert yaml.safe_load(target.read_bytes()) == yaml.safe_load(raw)
                    valid = runner.invoke(cli, ["validate"])
                    assert valid.exit_code == 0, valid.output
                    assert f"{TARGET}: valid YAML" in valid.output
                    _check_archive(old, _history(archive), before)
            if action in ("save", "broken", "missing", "unfinished"):
                assert (target.read_bytes() if target.exists() else None) == before
                assert _history(archive) == old
            sessions[session.id] = session
            if action != "unfinished":
                expected = None if action in ("broken", "missing") else {
                    "version": "1.0", "generated_from": "constrain", **yaml.safe_load(raw),
                }

        listed = [(s["id"], s["is_complete"]) for s in manager.list_all()]
        assert listed == [(key, s.phase == Phase.complete) for key, s in reversed(sessions.items())]
        assert all(manager.load(key) == s for key, s in sessions.items())
        files = {s["path"] / TARGET for s in list_archived_sessions(archive) if TARGET in s["files"]}
        assert files == _history(archive).keys()
    return failures


@pytest.mark.parametrize("revision", ["fenced", "colon"])
def test_validated_revision_exports(project, revision):
    assert not _run(project, [revision, "export"])


@pytest.mark.parametrize("source", ["broken", "missing"])
def test_invalid_source_preserves_target_and_history(project, source):
    assert not _run(project, ["revise", "export", "edit", source, "export"])


def test_no_completed_session_preserves_edit(project):
    assert not _run(project, ["edit", "export"])


def test_unfinished_revision_keeps_last_completion(project):
    assert not _run(project, ["save", "edit", "unfinished", "export"])


@pytest.mark.parametrize("seconds", [-1, 1])
def test_sequence_order_is_independent_of_wall_clock(project, seconds):
    class Adjusted(datetime):
        @classmethod
        def now(cls, tz=None):
            saved = (project / ".constrain" / "sessions" / "run-1.json").exists()
            return cls(2025, 1, 1, tzinfo=tz) + timedelta(seconds=seconds if saved else 0)

    with patch("constrain.models.datetime", Adjusted):
        assert not _run(project, ["save", "edit", "unfinished", "export"])


def test_interrupted_write_preserves_edit_and_history(project):
    assert not _run(project, ["revise", "export", "edit", "interrupt"])


def test_overlapping_exports_archive_both_predecessors(project):
    assert not _run(project, ["edit", "save", "overlap"])


def test_schema_hint_sequences(project, monkeypatch):
    failures = []
    started = monotonic()
    for seed in range(10):
        actions = Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
        root = project / str(seed)
        root.mkdir()
        monkeypatch.chdir(root)
        failures.extend(f"seed {seed}: {error}" for error in _run(root, actions))
    assert monotonic() - started < 30
    assert not failures, "\n".join(failures)
