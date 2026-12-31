"""Offline synthesis and recovery for seasonal textile interviews."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from unittest.mock import Mock

import pytest
import yaml
from click.testing import CliRunner

from constrain.backends import Completion
from constrain.cli import cli
from constrain.engine import ConversationEngine
from constrain.models import Message, Phase, Posture, Session
from constrain.session import SessionManager
from constrain.synthesizer import validate_yaml_content, write_artifacts

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
SEASONS = ("Winter", "Summer")
ANSWERS = {"Winter": "wool", "Summer": "linen"}
SECTIONS = {
    "constraints.yaml": ("CONSTRAINTS", "constraints: []"),
    "trust_policy.yaml": ("TRUST_POLICY", "trust: {}"),
    "component_map.yaml": ("COMPONENT_MAP", "components: []"),
    "schema_hints.yaml": ("SCHEMA_HINTS", "field_hints: []"),
}
FILES = ("prompt.md", *SECTIONS, "boundary_register.yaml")
REGISTER = {"schema": "boundary-register/1", "entries": []}
EMPTY = "--- PROMPT ---\n--- CONSTRAINTS ---\nconstraints: []"
REPEATED = "--- PROMPT ---\n" + EMPTY
GOOD = "--- PROMPT ---\n# Textiles\n--- CONSTRAINTS ---\nconstraints: []"
INVALID = GOOD.replace("constraints: []", "[unfinished")
FAILURES = {
    "repeated": [REPEATED],
    "empty prompt": [EMPTY],
    "missing constraints": ["--- PROMPT ---\n# Textiles"],
    "empty constraints": [GOOD.removesuffix("constraints: []")],
    "failed repair": [INVALID, INVALID],
    "truncated": [Completion(GOOD, "max_tokens", 32)] * 3,
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    monkeypatch.setattr("constrain.cli.ensure_api_key", lambda: None)
    monkeypatch.setattr("constrain.cli.create_backend", lambda **kwargs: object())
    Path("prompt.md").write_bytes(b"# Previous textiles\r\n")
    for name, (_, body) in SECTIONS.items():
        Path(name).write_bytes(f"{body}\r\nnotes: Previous textiles\r\n".encode())
    Path("boundary_register.yaml").write_bytes(b"schema: boundary-register/1\r\nentries: []\r\n")
    return SessionManager(tmp_path)


def _files() -> dict[str, bytes]:
    return {name: Path(name).read_bytes() for name in FILES}


def _action(
    project: SessionManager, action: str, order: tuple[str, ...] = SEASONS,
    omitted: str = "", step: int = 0,
) -> str:
    transcript = []
    lines = []
    for season in order:
        transcript.append(("assistant", f"Which textile for {season}?"))
        if season != omitted:
            transcript.append(("user", ANSWERS[season]))
            lines.append(f"Season: {season}: {ANSWERS[season]}")

    session = Session(
        posture=Posture.critic, phase=Phase.synthesize, round=len(order),
        conversation=[Message(role=role, content=text) for role, text in transcript],
    )
    project.save(session)
    previous = _files()
    prompt = f"# Textiles {step}\n" + "\n".join(lines)
    raw = f"--- PROMPT ---\n{prompt}\n"
    for heading, body in SECTIONS.values():
        raw += f"--- {heading} ---\n{body}\nnotes: |-\n"
        raw += "".join(f"  {line}\n" for line in lines)

    replies = FAILURES.get(action, [raw])
    if action == "continued":
        cut = raw.index("Season") + 3
        replies = [Completion(raw[:cut], "max_tokens", 8), raw[cut:]]
    calls = Mock(side_effect=replies)
    with pytest.MonkeyPatch.context() as patch:
        # Order resume saves by action even if the wall clock stalls or goes backwards.
        clock = Mock()
        clock.now.return_value = START + timedelta(seconds=step)
        patch.setattr("constrain.models.datetime", clock)
        patch.setattr(ConversationEngine, "_call_api", calls)
        result = CliRunner().invoke(cli, ["resume", session.id], input="\n")

    saved = SessionManager(project.base_path).load(session.id)
    published = _files()
    assert calls.call_count == len(replies), result.output
    request = calls.call_args_list[0].args[1][0]["content"]
    assert request.endswith("\n\n".join(f"[{r}]\n{s}" for r, s in transcript))
    assert [(m.role, m.content) for m in saved.conversation] == transcript
    assert [a["text"] for a in saved.synthesis_attempts] == replies
    if action in FAILURES:
        assert result.exit_code != 0, result.output
        assert saved.phase == Phase.synthesize
        assert saved.synthesis_error
        assert project.find_latest_incomplete().id == session.id
        assert published == previous
        return session.id

    assert result.exit_code == 0, result.output
    assert saved.phase == Phase.complete
    assert saved.synthesis_error == ""
    assert saved.prompt_md == published["prompt.md"].decode() == prompt
    assert yaml.safe_load(saved.boundary_register_yaml) == REGISTER
    assert yaml.safe_load(published["boundary_register.yaml"]) == REGISTER
    # Check against the interview, independently of the staged YAML.
    checklist = {"Winter": "Season: Winter: wool", "Summer": "Season: Summer: linen"}
    notes = "\n".join(checklist[season] for season in order if season != omitted)
    expected = {
        "constraints.yaml": {"constraints": [], "notes": notes},
        "trust_policy.yaml": {"trust": {}, "notes": notes},
        "component_map.yaml": {"components": [], "notes": notes},
        "schema_hints.yaml": {"field_hints": [], "notes": notes},
    }
    stored = {
        "constraints.yaml": saved.constraints_yaml,
        "trust_policy.yaml": saved.trust_policy_yaml,
        "component_map.yaml": saved.component_map_yaml,
        "schema_hints.yaml": saved.schema_hints_yaml,
    }
    assert {name: yaml.safe_load(text) for name, text in stored.items()} == expected
    assert {name: yaml.safe_load(published[name]) for name in SECTIONS} == expected
    assert {name: validate_yaml_content(text, name) for name, text in stored.items()} == expected
    return session.id


@pytest.mark.parametrize("action", FAILURES)
def test_incomplete_synthesis_preserves_publications(project: SessionManager, action: str) -> None:
    _action(project, action)


def test_literal_notes_survive_publication(project: SessionManager) -> None:
    _action(project, "literal")


def test_literal_notes_survive_validation() -> None:
    text = "notes: |-\n  Season: Winter: wool\n  Season: Summer: linen"
    assert validate_yaml_content(text, "constraints.yaml") == {
        "notes": "Season: Winter: wool\nSeason: Summer: linen",
    }


def _check_notes(tmp_path: Path, text: str, expected: dict) -> None:
    assert validate_yaml_content(text, "constraints.yaml") == expected
    write_artifacts("# Textiles", text, tmp_path)
    assert yaml.safe_load((tmp_path / "constraints.yaml").read_bytes()) == expected


@pytest.mark.parametrize("note", [
    "Season: Winter: wool",
    "!Important: no bleach",
    '!!bool "Wash: cold"',
    '!!int "Size: large"',
    '!!timestamp "Season: Winter"',
])
def test_unquoted_notes_are_repaired(tmp_path: Path, note: str) -> None:
    text = f"constraints: []\nnotes: {note}"
    _check_notes(tmp_path, text, {"constraints": [], "notes": note})


@pytest.mark.parametrize("care", ["Wash: cold", "!Important: no bleach"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_repair_preserves_literal_notes(tmp_path: Path, care: str, newline: str) -> None:
    text = newline.join([
        f"care: {care}", "notes: |-", "  Season: Winter: wool", "  Season: Summer: linen",
    ])
    _check_notes(tmp_path, text, {
        "care": care, "notes": "Season: Winter: wool\nSeason: Summer: linen",
    })


def test_repair_after_folded_notes(tmp_path: Path) -> None:
    text = "notes: >-\n  Season: Winter: wool\n  Season: Summer: linen\ncare: Wash: cold"
    _check_notes(tmp_path, text, {
        "notes": "Season: Winter: wool Season: Summer: linen", "care": "Wash: cold",
    })


@pytest.mark.parametrize("text, notes", [
    ('notes: !!str "Season: Winter: wool"', "Season: Winter: wool"),
    (
        "notes: >-\n  Season: Winter: wool\n  Season: Summer: linen",
        "Season: Winter: wool Season: Summer: linen",
    ),
    (
        "notes: |-\u2028  Season: Winter: wool\u2028  Season: Summer: linen",
        "Season: Winter: wool\u2028Season: Summer: linen",
    ),
])
def test_valid_note_styles_are_preserved(tmp_path: Path, text: str, notes: str) -> None:
    _check_notes(tmp_path, text, {"notes": notes})


def test_writing_literal_notes_does_not_require_numeric_conversion(tmp_path: Path) -> None:
    text = "notes: |-\n  Season: Winter: wool\ncode: " + "9" * 5000
    write_artifacts("# Textiles", text, tmp_path)
    assert (tmp_path / "constraints.yaml").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("publish_again", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
def test_resume_after_clock_change(
    project: SessionManager, monkeypatch: pytest.MonkeyPatch, rollback: bool,
    publish_again: bool,
) -> None:
    # Seed 0 starts with a failure, a publication, then another failure.
    clock = Mock()
    monkeypatch.setattr("constrain.models.datetime", clock)
    clock.now.return_value = START
    _action(project, "missing constraints", SEASONS[::-1])
    clock.now.return_value = START + timedelta(milliseconds=100)
    _action(project, "literal", SEASONS[::-1], "Summer", 1)
    clock.now.return_value = START + timedelta(milliseconds=200, seconds=-1 if rollback else 0)
    failed_id = _action(project, "failed repair", SEASONS[::-1], "Summer", 2)
    if publish_again:
        # A later completed interview must leave the failed repair resumable.
        clock.now.return_value = START + timedelta(seconds=3)
        _action(project, "literal", step=3)
    latest = project.find_latest_incomplete()
    assert latest is not None
    assert latest.id == failed_id
    assert [a["text"] for a in latest.synthesis_attempts] == [INVALID, INVALID]


@pytest.mark.parametrize("seed", range(10))
def test_seasonal_textile_sequence(project: SessionManager, seed: int) -> None:
    rng = Random(seed)
    for step in range(50):
        action = rng.choices(
            ["literal", "continued", *FAILURES], weights=[8, 3, 4, 1, 1, 1, 1, 1],
        )[0]
        order = rng.choice([SEASONS, SEASONS[::-1]])
        omitted = rng.choice(["", "", *SEASONS])
        _action(project, action, order, omitted, step)
