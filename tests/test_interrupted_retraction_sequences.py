"""A counted correction must survive interruption anywhere in its display."""

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock

import pytest
import yaml

from constrain.engine import ConversationEngine, EngineConfig
from constrain.models import Phase, Posture
from constrain.session import SessionManager
from constrain.synthesizer import write_artifacts

CORRECTION = "Use target-first instead of night-first because targets span nights."
REASON = "Retired night-first because targets span nights."
FILES = (
    "prompt.md", "constraints.yaml", "trust_policy.yaml",
    "component_map.yaml", "schema_hints.yaml",
)


def _reply(text: str, **update: object) -> str:
    data = {"ready_to_proceed": False, "problem_model_update": update}
    return f"{text}\n```json\n{json.dumps(data)}\n```"


def _items(system: str, heading: str) -> list[str]:
    lines = system.splitlines()
    if heading not in lines:
        return []
    items = []
    for line in lines[lines.index(heading) + 1:]:
        if not line.startswith("  - "):
            break
        items.append(line[4:])
    return items


class _Backend:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.contexts: list[tuple[list[str], list[str], list[str], list[dict]]] = []

    def complete(
        self, system: str, messages: list[dict], max_tokens: int | None = None
    ) -> str:
        if self.replies:
            return self.replies.pop(0)

        # Generate only from active requirements. The transcript also contains
        # the retired order, so searching the entire request would hide a loss.
        orders = _items(system, "Assumptions:")
        criteria = _items(system, "Acceptance Criteria:")
        self.contexts.append((orders, criteria, _items(system, "History:"), messages))
        summary = " / ".join(orders + criteria)
        return (
            f"--- PROMPT ---\n# {summary}\n"
            f"--- CONSTRAINTS ---\nconstraints: []\nsummary: {summary}\n"
            f"--- TRUST_POLICY ---\ntrust: {{}}\nsummary: {summary}\n"
            f"--- COMPONENT_MAP ---\ncomponents: []\nsummary: {summary}\n"
            f"--- SCHEMA_HINTS ---\nfield_hints: []\nsummary: {summary}\n"
        )


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("pause", ["clean", "prompt", "display"])
def test_retraction_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int, pause: str
) -> None:
    rng = Random(seed)
    criteria = ["Look up by night", "Look up by target"]
    rng.shuffle(criteria)
    confirmations = [f"Keep both lookups for set {i}." for i in range(rng.randint(1, 4))]
    replies = [
        _reply("Which order?", assumptions=["night-first"], acceptance_criteria=criteria),
        _reply(
            "Order changed.",
            remove={"assumptions": ["night-first"]},
            assumptions=["target-first"],
            history=[REASON],
        ),
        *[_reply(f"Confirmed set {i}.") for i in range(len(confirmations))],
        _reply("No further challenges."),
    ]
    answers = [CORRECTION, *confirmations]
    backend = _Backend(replies)
    manager = SessionManager(tmp_path)
    session = manager.create(Posture.adversarial)
    config = EngineConfig(understand_max=len(replies) - 1, challenge_min=1, challenge_max=1)
    monkeypatch.setattr(
        ConversationEngine, "_call_api",
        lambda self, system, messages: self.backend.complete(system, messages),
    )

    def run(current, inputs, interrupt_display=False):
        io = Mock()
        io.prompt.side_effect = inputs

        def display(text):
            if interrupt_display and text.strip() == "Order changed.":
                raise KeyboardInterrupt

        io.display.side_effect = display
        engine = ConversationEngine(
            current, manager, backend=backend, io=io, config=config, project_root=tmp_path,
        )
        engine.run_session()

    def transcript(saved):
        return [(message.role, message.content) for message in saved.conversation]

    expected = [
        ("user", "I'd like help articulating a problem I'm working on."),
        ("assistant", replies[0]),
    ]
    for answer, reply in zip(answers, replies[1:-1], strict=True):
        expected.extend([("user", answer), ("assistant", reply)])
    expected.extend([
        ("user", "Please challenge my problem description. Here's what I have so far."),
        ("assistant", replies[-1]),
    ])

    models = {}
    if pause == "clean":
        run(session, [*answers, ""])
    else:
        with pytest.raises(SystemExit) as stopped:
            run(session, [KeyboardInterrupt])
        assert stopped.value.code == 0
        initial = manager.load(session.id)
        assert transcript(initial) == expected[:2]
        assert initial.round == initial.understand_rounds == 1
        assert initial.problem_model.assumptions == ["night-first"]
        assert initial.problem_model.acceptance_criteria == criteria
        assert initial.problem_model.history == []

        with pytest.raises(SystemExit) as stopped:
            inputs = [CORRECTION] if pause == "display" else [CORRECTION, KeyboardInterrupt]
            run(initial, inputs, interrupt_display=pause == "display")
        assert stopped.value.code == 0
        saved = manager.load(session.id)
        assert transcript(saved) == expected[:4]
        assert saved.round == saved.understand_rounds == 2
        models["checkpoint"] = saved.problem_model
        run(manager.load(session.id), [*confirmations, ""])

    final = manager.load(session.id)
    assert final.phase == Phase.complete
    assert final.round == len(replies)
    assert final.understand_rounds == len(replies) - 1
    assert final.challenge_rounds == 1
    assert transcript(final) == expected
    [(orders, lookups, history, messages)] = backend.contexts
    [request] = messages
    assert request["role"] == "user"
    assert request["content"].endswith("\n\n".join(f"[{r}]\n{s}" for r, s in expected))

    out = tmp_path / "artifacts"
    write_artifacts(
        final.prompt_md, final.constraints_yaml, out,
        trust_policy_yaml=final.trust_policy_yaml,
        component_map_yaml=final.component_map_yaml,
        schema_hints_yaml=final.schema_hints_yaml,
        boundary_register_yaml=final.boundary_register_yaml,
    )
    register = out / "boundary_register.yaml"
    assert register.read_text(encoding="utf-8") == final.boundary_register_yaml
    assert yaml.safe_load(final.boundary_register_yaml) == {
        "schema": "boundary-register/1", "entries": [],
    }
    assert final.problem_model.boundary_register == []

    # Compare every stage against the answers, even when the checkpoint is stale.
    actual: dict[str, tuple[list[str], list[str], list[str]] | str] = {
        "synthesis": (orders, lookups, history),
    }
    models["final"] = final.problem_model
    for label, model in models.items():
        actual[label] = (
            model.assumptions, model.acceptance_criteria, model.history,
        )
    expected_values: dict[str, tuple[list[str], list[str], list[str]] | str] = {
        key: (["target-first"], criteria, [REASON]) for key in actual
    }
    for name in FILES:
        text = (out / name).read_text(encoding="utf-8")
        if name == "prompt.md":
            actual[name] = text.removeprefix("# ")
        else:
            actual[name] = yaml.safe_load(text)["summary"]
    expected_summary = " / ".join(["target-first", *criteria])
    expected_values.update(dict.fromkeys(FILES, expected_summary))
    assert actual == expected_values
