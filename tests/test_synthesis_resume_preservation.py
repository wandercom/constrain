"""Resuming synthesis must preserve previous exports and received replies."""

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock

import pytest
from click.testing import CliRunner, Result

from constrain.backends import Completion
from constrain.cli import cli
from constrain.engine import ConversationEngine
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager

OUTPUTS = ("prompt.md", "constraints.yaml", "schema_hints.yaml", "boundary_register.yaml")
ARCHIVE = Path(".constrain/archive")
TEXT = (
    "--- PROMPT ---\n# Draft\n--- CONSTRAINTS ---\nconstraints: []\n"
    "--- SCHEMA_HINTS ---\nfield_hints: []"
)
GOOD = Completion(TEXT, "end_turn", 32)
PARTIAL = Completion("--- PROMPT ---\npartial", "end_turn", 7)
BAD = Completion(TEXT.replace("constraints: []", "[invalid"), "end_turn", 30)
CUT = Completion("--- PROMPT ---\n# Dr", "max_tokens", 8)
LIMIT = Completion(TEXT, "length", 32)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    monkeypatch.setattr("constrain.cli.ensure_api_key", lambda: None)
    monkeypatch.setattr("constrain.cli.create_backend", lambda **kwargs: object())
    for name in OUTPUTS:
        Path(name).write_bytes(f"# Previous {name}\r\n".encode())
    return SessionManager(tmp_path)


def _start(manager: SessionManager) -> str:
    session = Session(posture=Posture.critic, phase=Phase.synthesize, round=1)
    manager.save(session)
    return session.id


def _resume(session_id: str, *replies: Completion | None, feedback: str = "") -> Result:
    calls = Mock(side_effect=[
        reply if reply is not None else KeyboardInterrupt for reply in replies
    ])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ConversationEngine, "_call_api", calls)
        result = CliRunner().invoke(cli, ["resume", session_id], input=feedback + "\n")
    assert calls.call_count == len(replies), result.output
    return result


def _attempt(reply: Completion, continuation: bool = False) -> dict:
    return {
        "text": str(reply),
        "stop_reason": reply.stop_reason,
        "output_tokens": reply.output_tokens,
        "continuation": continuation,
    }


def _exports() -> dict[Path, bytes]:
    paths = [Path(name) for name in OUTPUTS] + list(ARCHIVE.glob("*/*"))
    return {path: path.read_bytes() for path in paths if path.is_file()}


@pytest.mark.parametrize("point", ["error_save", "final_save", "archive"])
def test_interrupted_synthesis_preserves_bytes_and_reply(
    project: SessionManager, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    session_id = _start(project)
    previous = _exports()
    replace, rename = Path.replace, Path.rename
    interrupted = False

    def interrupt_replace(source: Path, target: Path) -> Path:
        nonlocal interrupted
        if not interrupted and target.name == f"{session_id}.json":
            staged = json.loads(source.read_bytes())
            if (point == "error_save" and staged["synthesis_error"]) or (
                point == "final_save" and staged["phase"] == "complete"
            ):
                interrupted = True
                raise KeyboardInterrupt
        return replace(source, target)

    def interrupt_rename(source: Path, target: Path) -> Path:
        nonlocal interrupted
        moved = rename(source, target)
        if not interrupted and source.name == "schema_hints.yaml":
            interrupted = True
            raise KeyboardInterrupt
        return moved

    if point == "archive":
        monkeypatch.setattr(Path, "rename", interrupt_rename)
    else:
        monkeypatch.setattr(Path, "replace", interrupt_replace)
    reply = PARTIAL if point == "error_save" else GOOD
    result = _resume(session_id, reply)
    assert interrupted, result.output
    assert project.load(session_id).synthesis_attempts == [_attempt(reply)]
    after = _exports()
    if point == "archive":
        # A move may have finished. Account for each file in either location.
        assert len(after) == len(previous)
        assert {Path(path.name): data for path, data in after.items()} == previous
    else:
        assert after == previous

    if point == "error_save":
        assert project.load(session_id).phase == Phase.synthesize
        retry = _resume(session_id, GOOD)
        assert retry.exit_code == 0, retry.output
        saved = project.load(session_id)
        assert saved.phase == Phase.complete
        assert saved.synthesis_attempts == [_attempt(PARTIAL), _attempt(GOOD)]
        assert Path("prompt.md").read_text() == "# Draft"


def test_overlapping_resume_after_error_save_keeps_both_replies(
    project: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _start(project)
    previous = _exports()
    other = Completion("--- PROMPT ---\nsecond", "end_turn", 9)
    replace = Path.replace
    inner = []

    def resume_after_save(source: Path, target: Path) -> Path:
        moved = replace(source, target)
        if target.name == f"{session_id}.json" and project.load(session_id).synthesis_error:
            # The first command has saved its error but has not returned yet.
            monkeypatch.setattr(Path, "replace", replace)
            inner.append(_resume(session_id, other))
        return moved

    monkeypatch.setattr(Path, "replace", resume_after_save)
    outer = _resume(session_id, PARTIAL)
    assert outer.exit_code != 0
    assert len(inner) == 1 and inner[0].exit_code != 0, outer.output
    assert project.load(session_id).synthesis_attempts == [_attempt(PARTIAL), _attempt(other)]
    assert _exports() == previous


@pytest.mark.parametrize("seed", range(1, 11))
def test_resume_sequence_preserves_exports_and_history(project: SessionManager, seed: int) -> None:
    scripts = {
        "missing": (PARTIAL,),
        "empty": (Completion(f"{PARTIAL}\n--- CONSTRAINTS ---\n", "end_turn", 11),),
        "exhaust": (LIMIT, LIMIT, LIMIT),
        "bad_repair": (BAD, BAD),
        "revision": (GOOD, PARTIAL),
        "interrupt": (CUT, None),
        "accept": (GOOD,),
        "split": (CUT, Completion(TEXT[len(CUT):], "end_turn", 24)),
        "repair": (BAD, GOOD),
    }
    actions = Random(seed).choices(list(scripts), weights=(10, 7, 8, 8, 7, 8, 7, 8, 5), k=50)
    session_id = _start(project)
    history = []
    for step, action in enumerate(actions, 1):
        context = f"seed={seed} step={step} action={action}"
        previous = _exports()
        feedback = "Keep the original units." if action == "revision" else ""
        replies = scripts[action]
        result = _resume(session_id, *replies, feedback=feedback)
        for index, reply in enumerate(replies):
            if reply is not None:
                history.append(_attempt(reply, index > 0 and action in ("exhaust", "split")))
        saved = project.load(session_id)
        assert saved.synthesis_attempts == history, context
        pending = project.find_latest_incomplete()
        after = _exports()
        if action in ("accept", "split", "repair"):
            assert result.exit_code == 0, result.output
            assert pending is None and saved.phase == Phase.complete, context
            assert not saved.synthesis_error, context
            assert Path("prompt.md").read_text() == "# Draft", context
            added = after.keys() - previous.keys()
            assert len(added) == len(OUTPUTS), context
            assert {p.name: after[p] for p in added} == {
                name: previous[Path(name)] for name in OUTPUTS
            }, context
            for path, data in previous.items():
                if ARCHIVE in path.parents:
                    assert after[path] == data, context
            if step < len(actions):
                session_id = _start(project)
                history = []
        else:
            if action != "interrupt":
                assert result.exit_code != 0 and saved.synthesis_error, context
            assert saved.phase == Phase.synthesize, context
            assert pending is not None and pending.id == session_id, context
            assert after == previous, context
