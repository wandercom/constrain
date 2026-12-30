"""Overlapping saves must publish only the transcript of the committing writer."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from threading import Event
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Message, Phase, Posture, Session
from constrain.session import SessionManager

STAMP = "2025-05-01T09:00:00+00:00"
REQUIREMENTS = (
    {"title": "Display", "requirements": [{"item": "pots", "location": "low shelf"}]},
    {"title": "Display", "requirements": [{"item": "quilts", "location": "back wall"}]},
)
ACTIONS = ("save", "reverse", "reload", "list", "overlap")


def _transcript(reverse: bool) -> Session:
    order = REQUIREMENTS[::-1] if reverse else REQUIREMENTS
    request = json.dumps({"event": "craft fair", "displays": order})
    return Session(
        id="craft-fair-displays",
        posture=Posture.critic,
        phase=Phase.challenge if reverse else Phase.understand,
        understand_rounds=1,
        challenge_rounds=int(reverse),
        created_at=STAMP,
        conversation=[
            Message(role="user", content=request, timestamp=STAMP),
            Message(role="assistant", content="Keep the aisle clear.\nLabel both displays.", timestamp=STAMP),
        ],
    )


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    monkeypatch.chdir(tmp_path)
    return SessionManager(tmp_path)


def _check_commit(manager: SessionManager, expected: Session) -> None:
    path = manager.base_path / ".constrain" / "sessions" / f"{expected.id}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == expected.model_dump(mode="json")
    assert manager.load(expected.id) == expected
    summary = {
        "id": expected.id,
        "phase": expected.phase.value,
        "posture": expected.posture.value,
        "created_at": expected.created_at,
        "updated_at": expected.updated_at,
        "understand_rounds": expected.understand_rounds,
        "challenge_rounds": expected.challenge_rounds,
        "is_complete": expected.phase == Phase.complete,
    }
    assert manager.list_all() == [summary]
    listing = CliRunner().invoke(cli, ["list"], catch_exceptions=False)
    assert listing.exit_code == 0, listing.output
    rows = [line.split() for line in listing.output.splitlines()[2:]]
    rounds = expected.understand_rounds + expected.challenge_rounds
    assert rows == [[expected.id, expected.phase.value, str(rounds), "***", expected.updated_at[:19]]]


def _overlap(manager: SessionManager, first: Session, second: Session, *, fail_second: bool) -> None:
    replace = os.replace
    first_staged = Event()
    second_staged = Event()
    release_second = Event()

    def ordered_replace(source, target) -> None:
        if not first_staged.is_set():
            first_staged.set()
            assert second_staged.wait(5), "second save did not stage"
        else:
            second_staged.set()
            assert release_second.wait(5), "first save did not finish"
            if fail_second:
                raise OSError("mock replacement failure")
        replace(source, target)

    # Path.replace delegates to os.replace. Gate publication without assuming temp names.
    with patch.object(os, "replace", ordered_replace), ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(manager.save, first)
        try:
            assert first_staged.wait(5), "first save did not stage"
            later = pool.submit(manager.save, second)
            earlier.result(timeout=5)
            published = manager.load(first.id)
        finally:
            release_second.set()
        error = later.exception(timeout=5)

    assert published == first, f"first save published another transcript, second error={error!r}"
    if fail_second:
        assert isinstance(error, RuntimeError)
        assert "mock replacement failure" in str(error)
        _check_commit(manager, first)
    else:
        later.result()
        _check_commit(manager, second)


def test_failed_replacement_preserves_overlapping_commit(manager: SessionManager) -> None:
    _overlap(manager, _transcript(False), _transcript(True), fail_second=True)


def test_overlapping_saves_publish_in_order(manager: SessionManager) -> None:
    _overlap(manager, _transcript(False), _transcript(True), fail_second=False)


@pytest.mark.parametrize("seed", range(10))
def test_session_transcript_sequence(manager: SessionManager, seed: int) -> None:
    actions = Random(seed).choices(ACTIONS, weights=(3, 3, 2, 2, 1), k=50)
    committed = _transcript(False)
    manager.save(committed)
    failures = []
    for step, action in enumerate(actions, 1):
        try:
            if action == "overlap":
                committed = _transcript(True)
                _overlap(manager, _transcript(False), committed, fail_second=False)
            elif action in ("save", "reverse"):
                committed = _transcript(action == "reverse")
                manager.save(committed)
                _check_commit(manager, committed)
            elif action == "reload":
                assert manager.load(committed.id) == committed
            else:
                _check_commit(manager, committed)
        except AssertionError as error:
            failures.append(f"seed={seed} step={step} action={action}: {error}")

    assert not failures, f"{len(failures)} inconsistent commits. First: {failures[0]}"
