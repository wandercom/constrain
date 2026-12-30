"""Prompts preserve supplied context and artifact structure, and every posture is selectable."""

import random

import pytest

from constrain.boundary import render_boundary_register
from constrain.models import BoundaryEntry, BoundarySide, Phase, Posture, ProblemModel
from constrain.posture import get_prime_prompt, get_revision_prompt, get_system_prompt, select_posture


QUESTIONS = ["Who can archive a sketch?", "When do archived sketches expire?"]


def test_prompts_preserve_document_and_open_questions() -> None:
    document = "Sketch catalog\n\n  Keep the original palette.\nRecord each edit."
    model = ProblemModel(open_questions=QUESTIONS)
    prime = get_prime_prompt(document, model)
    assert document in prime
    for prompt in (
        prime,
        get_system_prompt(Phase.understand, model),
        get_system_prompt(Phase.synthesize, model),
        get_revision_prompt("Describe the palette.", model),
    ):
        for question in QUESTIONS:
            assert question in prompt


@pytest.mark.parametrize("posture", list(Posture))
def test_challenge_requires_storage_probe(posture: Posture) -> None:
    model = ProblemModel(open_questions=QUESTIONS)
    prompt = get_system_prompt(Phase.challenge, model, posture)
    for question in QUESTIONS:
        assert question in prompt
    assert "You MUST also include at least one storage obligation probe." in prompt


def test_revision_preserves_feedback_and_rendered_register() -> None:
    entry = BoundaryEntry(
        id="sketch-table",
        kind="table",
        relation="equal",
        description="Sketch storage shared by the editor and gallery",
        sides=[
            BoundarySide(party="editor", role="defines", value="sketch_v2"),
            BoundarySide(party="gallery", role="consumes", value="sketch_v2"),
        ],
    )
    model = ProblemModel(boundary_register=[entry])
    feedback = "Explain how the gallery reads sketches.\nInclude archived sketches."
    prompt = get_revision_prompt(feedback, model)
    assert feedback in prompt
    assert render_boundary_register([entry]) in prompt


def test_artifact_prompts_specify_exact_delimiters_once_in_order() -> None:
    model = ProblemModel()
    for prompt in (
        get_system_prompt(Phase.synthesize, model),
        get_revision_prompt("Clarify edit history.", model),
    ):
        assert [line for line in prompt.splitlines() if line.startswith("---")] == [
            "--- PROMPT ---",
            "--- CONSTRAINTS ---",
            "--- TRUST_POLICY ---",
            "--- COMPONENT_MAP ---",
            "--- SCHEMA_HINTS ---",
        ]


def test_mixed_case_posture_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONSTRAIN_POSTURE", "SkEpTiC")
    assert select_posture() is Posture.skeptic


def test_random_selection_offers_every_posture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONSTRAIN_POSTURE", raising=False)
    candidates = list(Posture)
    offered = []

    def choose_last(options: list[Posture]) -> Posture:
        offered.append(list(options))
        return options[-1]

    monkeypatch.setattr(random, "choice", choose_last)
    assert select_posture() is candidates[-1]
    assert offered == [candidates]
