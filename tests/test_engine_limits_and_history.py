"""Priming keeps exact prefixes, synthesis keeps recent answers and records retries."""

from pathlib import Path

import pytest

from constrain.backends import Completion
from constrain.engine import ConversationEngine
from constrain.models import Message, Posture, Session
from constrain.posture import get_prime_prompt
from constrain.session import SessionManager


class _Backend:
    def __init__(self, *responses: str) -> None:
        self.responses = iter(responses)
        self.prompts: list[str] = []

    def complete(self, system: str, messages: list[dict]) -> str:
        self.prompts.append(system)
        return next(self.responses)


def _engine(tmp_path: Path, backend: _Backend) -> ConversationEngine:
    session = Session(posture=Posture.collaborator)
    return ConversationEngine(session, SessionManager(tmp_path), backend=backend)


@pytest.mark.parametrize("extra_document", ["", "!"])
@pytest.mark.parametrize("extra_display", ["", "?"])
def test_priming_keeps_exact_prefixes(
    tmp_path: Path, extra_document: str, extra_display: str
) -> None:
    document = "A" + "x" * 99_998 + "Z"
    display = "B" + "y" * 198 + "W"
    path = tmp_path / "notes.txt"
    path.write_text(document + extra_document, encoding="utf-8")
    backend = _Backend(display + extra_display)
    engine = _engine(tmp_path, backend)

    result = engine.prime_with_document(path)

    assert backend.prompts == [get_prime_prompt(document, engine.session.problem_model)]
    assert result["summary"] == display


def test_saved_attempts_distinguish_continuation(tmp_path: Path) -> None:
    backend = _Backend(
        Completion("--- PROMPT ---\n# Gar", stop_reason="max_tokens"),
        Completion("den\n--- CONSTRAINTS ---\nconstraints: []\n", stop_reason="end_turn"),
    )
    engine = _engine(tmp_path, backend)

    artifacts = engine._generate_artifacts("Write artifacts", [{"role": "user", "content": "Go"}])

    assert artifacts.prompt_md == "# Garden"
    saved = engine.session_mgr.load(engine.session.id)
    assert [attempt["continuation"] for attempt in saved.synthesis_attempts] == [False, True]


@pytest.mark.parametrize("padding", [20, 150_000])
def test_synthesis_keeps_recent_transcript(tmp_path: Path, padding: int) -> None:
    engine = _engine(tmp_path, _Backend())
    question = "Which identifier? " + ("0123456789" * (padding // 10))
    engine.session.conversation = [
        Message(role="user", content="Use early_17"),
        Message(role="assistant", content=question),
        Message(role="user", content="Correction: use recent_42"),
    ]
    transcript = (
        f"[user]\nUse early_17\n\n[assistant]\n{question}\n\n"
        "[user]\nCorrection: use recent_42"
    )

    request = engine._synthesis_request()

    _, separator, history = request.partition(":\n\n")
    assert separator
    if padding == 20:
        assert history == transcript
    else:
        assert history == "(earlier transcript truncated)\n" + transcript[-150_000:]
