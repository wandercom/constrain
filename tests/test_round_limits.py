"""Seeded offline interviews exercise round settings and saved phase limits."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
from random import Random
from threading import Barrier
from unittest.mock import patch

import pytest
from click.testing import CliRunner, Result

from constrain.cli import cli, resolve_config
from constrain.engine import ConversationEngine, EngineConfig
from constrain.models import Phase, Session
from constrain.session import SessionManager

NAMES = ("min-understand", "max-understand", "min-challenge", "max-challenge")
KEYS = tuple("CONSTRAIN_" + name.upper().replace("-", "_") for name in NAMES)
DEFAULTS = (2, 10, 2, 10)
PHASES = (Phase.understand, Phase.challenge)
ODDS = {
    "defaults": 7, "flags": 6, "environment": 9, "mixed": 9, "override": 6,
    "equal": 8, "reversed": 8, "bad_flag": 6, "bad_env": 7, "empty": 4,
    "negative_cap": 4, "interrupt": 7, "resume": 6, "eof": 4, "repeat": 5,
    "parallel": 4,
}


@dataclass(frozen=True)
class Action:
    kind: str
    flags: tuple = (None,) * 4
    values: tuple = (None,) * 4
    ready: tuple = (1, 1)
    target: int = 0


def generate(rng: Random, kind: str) -> Action:
    flags: list[int | str | None] = [None] * 4
    values: list[int | str | None] = [None] * 4
    i = rng.randrange(4)
    start = i // 2 * 2
    ready = tuple(rng.choice((1, 2, 3, 99)) for _ in PHASES)
    limits = sorted(rng.sample(range(1, 7), 2)) + sorted(rng.sample(range(1, 7), 2))
    if kind in ("environment", "resume"):
        values = list(limits)
    elif kind == "mixed":
        mask = rng.randint(1, 14)
        for j, value in enumerate(limits):
            (flags if mask & (1 << j) else values)[j] = value
    elif kind == "override":
        flags[i] = limits[i]
        values = list(limits)
        values[i] = rng.choice(("", "bad", "0", "12"))
    elif kind == "equal":
        flags = [limits[0]] * 2 + [limits[2]] * 2
    elif kind == "reversed":
        flags[start] = 5
        values[start + 1] = 3
    elif kind == "bad_flag":
        flags[i] = rng.choice(("bad", "2.5", ""))
    elif kind == "bad_env":
        values[i] = rng.choice(("bad", "2.5", "0", "-1", " "))
    elif kind == "empty":
        values[i] = ""
    elif kind == "negative_cap":
        flags[start : start + 2] = [-1, -1]
    elif kind == "interrupt":
        flags = [2, 4, 2, 4]
        ready = (99, 99)
    elif kind == "parallel":
        flags, values = list(limits), [7, 8, 9, 10]
    elif kind in ("flags", "eof"):
        flags = list(limits)
    else:
        assert kind == "defaults"
    return Action(kind, tuple(flags), tuple(values), ready, i // 2)


INVALID = {"bad_flag", "bad_env", "empty", "negative_cap", "reversed"}


def _actions(seed: int) -> list[Action]:
    rng = Random(seed)
    actions = []
    for _ in range(50):
        kind = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
        if kind == "repeat":
            actions.append(actions[-1] if actions else Action("defaults"))
        else:
            actions.append(generate(rng, kind))
    return actions


SEQUENCES = [_actions(seed) for seed in range(10)]


def _limits(config: EngineConfig) -> tuple[int, ...]:
    return (
        config.understand_min,
        config.understand_max,
        config.challenge_min,
        config.challenge_max,
    )


class Interview:
    """Script the two interview phases and leave synthesis outside the trial."""

    def __init__(self, action: Action) -> None:
        self.action = action
        self.calls = [0, 0]
        self.config: tuple[int, ...] | None = None
        self.replies: list[str] = []
        self.turns: list[tuple[str, str]] = []

    def run(self, session: Session, mgr: SessionManager, config: EngineConfig, **kwargs) -> None:
        self.config = _limits(config)
        self.session = session
        engine = ConversationEngine(session, mgr, backend=self, io=self, config=config)
        engine.run_session()

    def complete(self, system: str, messages: list[dict]) -> str:
        i = PHASES.index(self.session.phase)
        self.calls[i] += 1
        assert self.calls[i] <= 11, "unbounded phase"
        ready = self.calls[i] >= self.action.ready[i]
        data = json.dumps({"ready_to_proceed": ready})
        reply = f"{self.session.phase.value} reply {self.calls[i]}\n```json\n{data}\n```"
        if not self.turns or self.turns[-1][0] == "assistant":
            # The engine supplies the opening user message for each new phase.
            assert messages[-1]["role"] == "user"
            self.turns.append(("user", messages[-1]["content"]))
        self.turns.append(("assistant", reply))
        self.replies.append(reply)
        return reply

    def display(self, text: str) -> None:
        pass

    def prompt(self, prefix: str) -> str:
        if self.session.phase == PHASES[self.action.target]:
            if self.action.kind == "interrupt":
                raise KeyboardInterrupt
            if self.action.kind == "eof":
                raise EOFError
        answer = f"Continue {self.session.phase.value} after round {self.session.round}"
        self.turns.append(("user", answer))
        return answer


def parallel(action: Action) -> None:
    barrier = Barrier(2)

    def resolve(limits: tuple) -> tuple:
        barrier.wait(timeout=5)
        return _limits(resolve_config(*limits))

    pairs = [action.flags, action.values]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(resolve, pairs)) == pairs, "concurrent settings crossed"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("constrain.cli.ensure_api_key", lambda: None)
    monkeypatch.setattr(ConversationEngine, "_run_synthesis", lambda self: None)
    monkeypatch.setattr(
        ConversationEngine, "_call_api", lambda self, *args: self.backend.complete(*args)
    )


def _invoke(action: Action, prior: Session | None = None) -> tuple[Result, Interview]:
    args = [] if action.kind in ("defaults", "flags", "resume") else ["new"]
    if prior:
        args = ["resume", prior.id]
    overrides: dict[str, str | None] = {
        "CONSTRAIN_POSTURE": "critic",
        "CONSTRAIN_MAX_TOKENS": None,
    }
    for key, name, flag, value in zip(KEYS, NAMES, action.flags, action.values):
        overrides[key] = None if value is None else str(value)
        if flag is not None:
            args.append(f"--{name}={flag}")
    trial = Interview(action)
    with patch("constrain.cli._run_engine", trial.run):
        result = CliRunner().invoke(cli, args, env=overrides)

    return result, trial


# Invalid draws start in their own directories and never consume a pending resume.
@pytest.mark.parametrize(
    "action",
    [
        pytest.param(action, id=f"{action.kind}-{seed}-{draw}")
        for seed, actions in enumerate(SEQUENCES)
        for draw, action in enumerate(actions, 1)
        if action.kind in INVALID
    ],
)
def test_invalid_round_limits(tmp_path: Path, action: Action) -> None:
    with chdir(tmp_path):
        result, trial = _invoke(action)
    assert result.exit_code != 0, action
    assert "Error:" in result.output
    assert trial.config is None
    assert not list(tmp_path.rglob("*.json"))
    if action.kind in ("empty", "bad_env"):
        index = next(i for i, value in enumerate(action.values) if value is not None)
        assert KEYS[index] in result.output
    elif action.kind == "reversed":
        assert PHASES[action.target].value in result.output


def _interview(action: Action, prior: Session | None) -> Session:
    limits = tuple(
        flag if flag is not None else value if value is not None else default
        for flag, value, default in zip(action.flags, action.values, DEFAULTS)
    )
    result, trial = _invoke(action, prior)
    mgr = SessionManager(Path.cwd())
    rows = mgr.list_all()
    assert result.exit_code == 0, (result.output, result.exception)
    assert trial.config == limits, (trial.config, limits)
    assert len(rows) == 1
    row = rows[0]
    saved = mgr.load(row["id"])
    counts = (saved.understand_rounds, saved.challenge_rounds)
    assert counts == (row["understand_rounds"], row["challenge_rounds"])
    assert saved.round == sum(counts) == sum(m.role == "assistant" for m in saved.conversation)
    assert row["phase"] == saved.phase.value
    if prior:
        assert saved.id == prior.id
        assert saved.conversation[: len(prior.conversation)] == prior.conversation

    new_turns = saved.conversation[len(prior.conversation) if prior else 0 :]
    assert [(m.role, m.content) for m in new_turns] == trial.turns
    replies = [m.content for m in saved.conversation if m.role == "assistant"]
    assert replies[prior.round if prior else 0 :] == trial.replies
    before = (prior.understand_rounds, prior.challenge_rounds) if prior else (0, 0)
    end = Phase.synthesize
    for i, phase in enumerate(PHASES):
        low, high = limits[2 * i : 2 * i + 2]
        if (prior and i < PHASES.index(prior.phase)) or end != Phase.synthesize:
            target = before[i]
        else:
            target = max(before[i], min(high, max(low, before[i] + action.ready[i])))
            if action.target == i and action.kind in ("interrupt", "eof") and target > 1:
                target = 1
                if action.kind == "interrupt":
                    end = phase
        assert counts[i] == target == before[i] + trial.calls[i], (phase, target, counts)
    assert saved.phase == end
    return saved


def test_challenge_interrupt_and_resume(tmp_path: Path) -> None:
    with chdir(tmp_path):
        prior = _interview(Action("interrupt", (2, 4, 2, 4), ready=(99, 99), target=1), None)
        assert prior.phase == Phase.challenge
        _interview(Action("resume", values=(2, 4, 2, 4)), prior)


@pytest.mark.parametrize("limits", [(0, 0, 2, 2), (2, 2, 0, 0), (2, 2, 2, 2)])
def test_equal_cli_bounds(tmp_path: Path, limits: tuple[int, ...]) -> None:
    with chdir(tmp_path):
        saved = _interview(Action("equal", flags=limits), None)
    assert (saved.understand_rounds, saved.challenge_rounds) == (limits[1], limits[3])


@pytest.mark.parametrize("seed", range(10))
def test_round_limits(tmp_path: Path, seed: int) -> None:
    pending = None
    for draw, action in enumerate(SEQUENCES[seed], 1):
        if action.kind in INVALID:
            continue
        if action.kind == "parallel":
            parallel(action)
            continue

        if action.kind == "resume" and pending:
            directory, prior = pending
            pending = None
        else:
            directory = tmp_path / str(draw)
            directory.mkdir()
            prior = None
        with chdir(directory):
            saved = _interview(action, prior)
        if action.kind == "interrupt":
            assert SessionManager(directory).find_latest_incomplete() == saved
            pending = directory, saved
        if pending:
            path, previous = pending
            assert SessionManager(path).load(previous.id) == previous
