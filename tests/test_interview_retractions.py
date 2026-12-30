"""Interview retractions through structured replies and persisted sessions."""

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import monotonic

import pytest

from constrain.boundary import blocking_findings
from constrain.engine import ConversationEngine, EngineConfig
from constrain.models import Posture, ProblemModel, Session
from constrain.session import SessionManager

ODDS = {
    "add": 14, "remove": 12, "near": 7, "replace": 10, "restate": 6,
    "malformed": 6, "repeat": 5, "paired": 6, "interrupt": 6,
    "declare": 7, "retire": 6, "correct": 6, "question": 3,
    "fence": 3, "truncated": 3,
}
OLD = "Only indented blocks count"
QUESTION = "Which blocks count?"
INITIAL = {
    "assumptions": [OLD, "Keep tabs", "keep tabs"],
    "dependencies": ["lexer", "buffer"],
    "open_questions": [QUESTION],
    "history": ["Initial draft"],
}
FACTS = [OLD, "Keep tabs", "keep tabs", "Fold spaces", "Keep spaces", "Allow café"]


@dataclass
class Action:
    name: str
    update: dict


def _boundary(key: str, corrected: bool) -> dict:
    return {
        "id": key, "kind": "field", "relation": "equal", "description": "Block tag",
        "sides": [
            {"party": "writer", "role": "defines", "value": "tag", "records": []},
            {"party": "reader", "role": "consumes", "value": "tag" if corrected else "label",
             "records": []},
        ],
    }


def _choose(rng: Random, state: dict, previous: Action | None) -> Action:
    name = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
    old = rng.choice(state["assumptions"] or FACTS)
    new = rng.choice([item for item in FACTS if item != old])
    key = rng.choice(list(state["boundary_register"]) or ["block", "line"])
    change: dict = {"remove": {"assumptions": [old]}, "history": ["Rule revised"]}
    if name == "add":
        return Action(name, {"assumptions": [new, new]})
    if name == "near":
        return Action(name, {"remove": {"assumptions": [old + " "]}})
    if name == "replace":
        return Action(name, {**change, "assumptions": [new]})
    if name == "restate":
        return Action(name, {**change, "assumptions": [old]})
    if name == "malformed":
        bad = rng.choice([None, [old], {"assumptions": old}, {"assumption": [old]}])
        return Action(name, {"remove": bad})
    if name == "repeat":
        return previous or Action(name, {"assumptions": [OLD]})
    if name == "paired":
        change["remove"]["dependencies"] = ["lexer"]
        change["dependencies"] = ["scanner"]
    if name == "declare":
        key = rng.choice(["block", "line"])
        entry = state["boundary_register"].get(key, _boundary(key, False))
        return Action(name, {"boundary_register": [entry]})
    if name in ("retire", "correct"):
        change["remove"]["boundary_register"] = [key]
        if name == "correct":
            change["remove"]["assumptions"] = [OLD]
            change["boundary_register"] = [_boundary(key, True)]
    if name == "question":
        change["remove"] = {"assumptions": [OLD], "open_questions": [QUESTION]}
        change["open_questions"] = ["Boundary between blocks defined by whitespace?"]
    if name == "fence":
        change["remove"]["assumptions"] = [OLD]
        change["assumptions"] = ["Blocks start with ```"]
    return Action(name, change)


class _Reply:
    """One structured response, then stop at the next input prompt."""

    def __init__(self, action: Action) -> None:
        self.action = action
        self.sent = False

    def complete(
        self, system: str, messages: list[dict], max_tokens: int | None = None
    ) -> str:
        assert not self.sent
        self.sent = True
        body = json.dumps({"ready_to_proceed": False, "problem_model_update": self.action.update})
        if self.action.name == "truncated":
            body = body[:-1]
        return "Revision.\n```json\n" + body + "\n```"

    def display(self, text: str) -> None:
        pass

    def prompt(self, prefix: str) -> str:
        if not self.sent:
            return "Review the draft."
        if self.action.name == "interrupt":
            raise KeyboardInterrupt
        raise EOFError


def _expected(state: dict, action: Action) -> None:
    if action.name in ("truncated", "malformed"):
        return
    update = action.update
    removed = update.get("remove", {})
    for field in INITIAL:
        kept = [item for item in state[field] if item not in removed.get(field, [])]
        state[field] = list(dict.fromkeys(kept + update.get(field, [])))
    register = state["boundary_register"]
    for key in removed.get("boundary_register", []):
        register.pop(key, None)
    for entry in update.get("boundary_register", []):
        register[entry["id"]] = entry


class _Trial:
    def __init__(self, root: Path) -> None:
        self.manager = SessionManager(root)
        self.session = Session(posture=Posture.critic, problem_model=ProblemModel(**INITIAL))
        self.state = {**INITIAL, "boundary_register": {}}

    def step(self, action: Action) -> None:
        reply = _Reply(action)
        engine = ConversationEngine(
            self.session, self.manager, backend=reply, io=reply,
            project_root=self.manager.base_path, config=EngineConfig(understand_max=60),
        )
        previous_round = self.session.round
        if action.name == "interrupt":
            with pytest.raises(SystemExit) as stopped:
                engine.run_session()
            assert stopped.value.code == 0
        else:
            engine._run_phase(self.session.phase)
            self.manager.save(self.session)

        assert reply.sent
        saved = self.manager.load(self.session.id)
        assert saved == self.session
        assert saved.round == previous_round + 1
        self.session = saved
        _expected(self.state, action)
        model = saved.problem_model
        register = self.state["boundary_register"]
        assert [e.model_dump() for e in model.boundary_register] == list(register.values())
        blockers = {f.entry_id for f in blocking_findings(engine._boundary_findings())}
        assert blockers == {k for k, e in register.items() if e["sides"][1]["value"] == "label"}
        for field in ("assumptions", "dependencies", "history"):
            assert getattr(model, field) == self.state[field], action

        plain = self.state["open_questions"]
        assert [q for q in model.open_questions if q in plain] == plain
        questions = [q for q in model.open_questions if q not in plain]
        wanted = [
            f'Boundary {key}: {side["party"]} ({side["role"]}) uses "{side["value"]}"'
            for key, entry in register.items() for side in entry["sides"]
        ]
        assert len(questions) == len(wanted)
        for prefix in wanted:
            assert sum(q.startswith(prefix) and "UNVERIFIED" in q for q in questions) == 1, (
                prefix, questions,
            )


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ConversationEngine, "_call_api",
        lambda self, system, messages: self.backend.complete(system, messages),
    )


def test_backticks_inside_replacement(tmp_path: Path) -> None:
    _Trial(tmp_path).step(Action("fence", {
        "remove": {"assumptions": [OLD]},
        "assumptions": ["Blocks start with ```"],
        "history": ["Rule revised"],
    }))


def test_plain_replacement_question_starting_with_boundary(tmp_path: Path) -> None:
    _Trial(tmp_path).step(Action("question", {
        "remove": {"assumptions": [OLD], "open_questions": [QUESTION]},
        "open_questions": ["Boundary between blocks defined by whitespace?"],
        "history": ["Rule revised"],
    }))


def test_same_id_correction_refreshes_verification_questions(tmp_path: Path) -> None:
    trial = _Trial(tmp_path)
    trial.step(Action("declare", {"boundary_register": [_boundary("block", False)]}))
    trial.step(Action("correct", {
        "remove": {"assumptions": [OLD], "boundary_register": ["block"]},
        "boundary_register": [_boundary("block", True)],
        "history": ["Rule revised"],
    }))


def test_in_place_boundary_correction(tmp_path: Path) -> None:
    trial = _Trial(tmp_path)
    trial.step(Action("declare", {"boundary_register": [_boundary("block", False)]}))
    trial.step(Action("correct", {"boundary_register": [_boundary("block", True)]}))


@pytest.mark.parametrize("closing", ["", "\n"])
def test_final_update_after_example(tmp_path: Path, closing: str) -> None:
    trial = _Trial(tmp_path)
    update = {"remove": {"assumptions": [OLD]}, "assumptions": ["Blocks start with ```"]}
    reply = _Reply(Action("replace", update))
    engine = ConversationEngine(trial.session, trial.manager, backend=reply, io=reply)
    example = '```json\n{"example": true}' + closing + "```\n"
    raw = example + reply.complete("", [])
    assert engine._parse_response(raw) == (example + "Revision.", update, False)


@pytest.mark.parametrize("key,role", [
    ("bad id", "defines"), ("block", "bad-role"), ("block", "defines"),
])
def test_failed_citation_after_reload(tmp_path: Path, key: str, role: str) -> None:
    trial = _Trial(tmp_path)
    entry = _boundary(key, True)
    entry["sides"][0].update(role=role, records=[{"kind": "file", "path": "missing.txt"}])
    reply = _Reply(Action("declare", {"boundary_register": [entry]}))
    engine = ConversationEngine(
        trial.session, trial.manager, backend=reply, io=reply, project_root=tmp_path,
    )
    engine._run_phase(trial.session.phase)
    model = trial.manager.load(trial.session.id).problem_model
    assert QUESTION in model.open_questions
    if key == "block" and role == "defines":
        assert len(model.boundary_register) == 1
        assert len(model.open_questions) == 3
        assert any("Where exactly is it recorded?" in q for q in model.open_questions)
    else:
        assert not model.boundary_register
        assert any(q.startswith("Rejected boundary entry") for q in model.open_questions)
        assert not any(q.startswith("Boundary ") for q in model.open_questions)


def test_exact_removal_before_repeated_addition(tmp_path: Path) -> None:
    trial = _Trial(tmp_path)
    trial.step(Action("near", {"remove": {"assumptions": ["Keep tabs "]}}))
    change = Action("restate", {
        "remove": {"assumptions": ["Keep tabs"]},
        "assumptions": ["Keep tabs"],
        "history": ["Rule revised"],
    })
    trial.step(change)
    trial.step(change)


def test_resume_after_interrupted_retraction(tmp_path: Path) -> None:
    trial = _Trial(tmp_path)
    trial.step(Action("interrupt", {
        "remove": {"assumptions": [OLD]},
        "history": ["Rule revised"],
    }))
    trial.step(Action("add", {"assumptions": ["Fold spaces"]}))


@pytest.mark.parametrize("bad", [None, [OLD], {"assumptions": OLD}, {"assumption": [OLD]}])
def test_malformed_removal(tmp_path: Path, bad: object) -> None:
    _Trial(tmp_path).step(Action("malformed", {"remove": bad}))


def test_truncated_retraction(tmp_path: Path) -> None:
    _Trial(tmp_path).step(Action("truncated", {"remove": {"assumptions": [OLD]}}))


def test_seeded_interview_retractions(tmp_path: Path) -> None:
    start = monotonic()
    failures = []
    for seed in range(10):
        rng = Random(seed)
        trial = _Trial(tmp_path / str(seed))
        previous = None
        for turn in range(1, 51):
            action = _choose(rng, trial.state, previous)
            try:
                trial.step(action)
            except AssertionError as exc:
                failures.append((seed, turn, action, str(exc)))
                # Continue the random stream without cascading from a corrupt session.
                trial = _Trial(tmp_path / str(seed))
                previous = None
            else:
                previous = action
    assert monotonic() - start < 30
    assert not failures, failures[0]
