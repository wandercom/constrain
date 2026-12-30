"""Resume only committed, unfinished interviews in chronological order."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from threading import Barrier
from time import monotonic
from typing import NamedTuple
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager

ODDS = {
    "save": 16, "restore": 7, "complete": 8, "damage": 6, "stage": 5,
    "latest": 10, "exact": 10, "prefix": 5, "empty": 4, "repeat": 6,
    "parallel": 6, "list": 6, "accept": 5, "menu": 3, "eof": 3,
}
IDS = [f"abcd1234-1111-4111-8111-{i:012d}" for i in range(6)]
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
WRITES = {"save", "restore", "complete", "damage", "stage"}


class Action(NamedTuple):
    step: int
    kind: str
    slot: int
    phase: str


def _generate(seed: int) -> list[Action]:
    rng = Random(seed)
    assert sum(ODDS.values()) == 100
    return [
        Action(i, rng.choices(list(ODDS), list(ODDS.values()))[0], rng.randrange(len(IDS)),
               rng.choice(["understand", "challenge", "synthesize"]))
        for i in range(50)
    ]


def _write(manager: SessionManager, saved: dict[str, Session], action: Action) -> None:
    step, kind, slot, phase = action
    sid = IDS[slot]
    path = manager._sessions_dir / f"{sid}.json"
    if kind == "damage":
        path.write_text('{"posture":', encoding="utf-8")
        saved.pop(sid, None)
        return

    now = START + timedelta(milliseconds=500 * step)
    stamp = now.isoformat()
    if kind == "restore":
        stamp = stamp.replace("+00:00", "Z")
    record = Session(
        id=sid, posture=Posture.critic, created_at=START.isoformat(), updated_at=stamp,
        phase=Phase.complete if kind == "complete" else Phase(phase),
        round=4, understand_rounds=4 if phase == "understand" and kind != "complete" else 2,
        challenge_rounds=0 if phase == "understand" and kind != "complete" else 2,
    )
    if kind == "stage":
        path.with_suffix(".json.tmp").write_text(record.model_dump_json(), encoding="utf-8")
        return
    saved[sid] = record.model_copy(deep=True)
    if kind == "restore":
        # A second writer preserves an existing UTC timestamp, as in _rewrite_session.
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    else:
        with patch("constrain.models.datetime") as clock:
            clock.now.return_value = now
            manager.save(record)


def _read_pair(root: Path, pool: ThreadPoolExecutor) -> list[Session | None]:
    ready = Barrier(2)

    def read() -> Session | None:
        ready.wait()
        return SessionManager(root).find_latest_incomplete()

    futures = [pool.submit(read) for _ in range(2)]
    return [job.result() for job in futures]


@pytest.fixture
def chooser(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    with patch("constrain.cli.ensure_api_key"), patch("constrain.cli._run_engine") as engine:
        runner = CliRunner()

        def invoke(args, expected=None, answer="", error=""):
            engine.reset_mock()
            result = runner.invoke(cli, args, input=answer)
            if expected is None:
                engine.assert_not_called()
            else:
                engine.assert_called_once()
                assert engine.call_args.args[0] == expected
            if error:
                assert result.exit_code != 0
                assert error in result.output.lower()
            else:
                assert result.exit_code == 0, result.output
            return result.output

        yield invoke


def _snapshot(manager):
    return {p.name: p.read_bytes() for p in manager._sessions_dir.iterdir()}


@pytest.fixture
def mixed(tmp_path):
    manager = SessionManager(tmp_path)
    manager._sessions_dir.mkdir(parents=True)
    saved = {}
    # Whole-second Z sorts after the newer fractional second as text.
    _write(manager, saved, Action(40, "restore", 0, "synthesize"))
    _write(manager, saved, Action(41, "save", 5, "challenge"))
    return manager, saved[IDS[5]], saved[IDS[0]]


@pytest.mark.parametrize("delay", [0, 6])
def test_parallel_reader_delay(mixed, monkeypatch, delay):
    manager, newer, _ = mixed
    wait = Barrier.wait
    arrivals = []

    def wait_for_peer(self, timeout=None):
        # Charge the simulated scheduling delay without sleeping in the suite.
        if timeout is not None and delay > timeout:
            self.abort()
        index = wait(self)
        arrivals.append(index)
        return index

    monkeypatch.setattr(Barrier, "wait", wait_for_peer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert _read_pair(manager.base_path, pool) == [newer, newer]
    assert sorted(arrivals) == [0, 1]


def test_latest_by_instant(mixed):
    manager, newer, _ = mixed
    assert manager.find_latest_incomplete() == newer


def test_omitted_id_resumes_newest(mixed, chooser):
    _, newer, _ = mixed
    chooser(["resume"], newer)


def test_accept_newest(mixed, chooser):
    _, newer, _ = mixed
    chooser([], newer, answer="y\n")


def test_list_by_instant(mixed):
    manager, newer, older = mixed
    assert [row["id"] for row in manager.list_all()] == [newer.id, older.id]


def test_printed_order(mixed, chooser):
    _, newer, older = mixed
    _check_table(chooser(["list"]), [newer, older])


def test_empty_id_with_candidate(mixed, chooser):
    chooser(["resume", ""], error="not found")


def test_empty_id_without_candidate(chooser):
    chooser(["resume", ""], error="not found")


def test_no_incomplete(chooser):
    chooser(["resume"], error="no incomplete")


def test_empty_list(chooser):
    chooser(["list"], error="no sessions")


def test_missing_id(mixed, chooser):
    chooser(["resume", IDS[1]], error="not found")


def test_shared_prefix(mixed, chooser):
    chooser(["resume", IDS[0][:8]], error="not found")


def test_prompt_eof(mixed, chooser):
    chooser([], error="aborted")


@pytest.mark.parametrize("kind,error", [
    ("complete", "already completed"),
    ("damage", "could not load"),
    ("stage", "not found"),
])
def test_excluded_records(tmp_path, chooser, kind, error):
    manager = SessionManager(tmp_path)
    saved = {}
    _write(manager, saved, Action(0, "save", 0, "understand"))
    _write(manager, saved, Action(1, kind, 1, "challenge"))
    before = _snapshot(manager)
    chooser(["resume", IDS[1]], error=error)
    chooser(["resume"], saved[IDS[0]])
    assert manager.find_latest_incomplete() == saved[IDS[0]]
    expected = [IDS[1], IDS[0]] if kind == "complete" else [IDS[0]]
    assert [row["id"] for row in manager.list_all()] == expected
    assert _snapshot(manager) == before


def _check_table(output, ordered):
    rows = [line.split() for line in output.splitlines() if line.startswith("abcd1234")]
    assert rows == [
        [s.id, s.phase.value, str(s.understand_rounds + s.challenge_rounds),
         "***", s.updated_at[:19]]
        for s in ordered
    ]


def _step(manager, saved, action, pool, invoke):
    kind = action.kind
    if kind in WRITES:
        _write(manager, saved, action)
    before = _snapshot(manager)
    ordered = sorted(saved.values(), key=lambda s: datetime.fromisoformat(s.updated_at), reverse=True)
    latest = next((s for s in ordered if s.phase != Phase.complete), None)
    for sid, session in saved.items():
        assert manager.load(sid) == session

    if kind in ("exact", "prefix", "empty"):
        sid = IDS[action.slot]
        if kind == "prefix":
            sid = sid[:8]
        elif kind == "empty":
            sid = ""
        target = saved.get(sid)
        if target is None:
            broken = f"{sid}.json" in before
            invoke(["resume", sid], error="could not load" if broken else "not found")
        elif target.phase == Phase.complete:
            invoke(["resume", sid], error="already completed")
        else:
            invoke(["resume", sid], target)
    elif kind == "list":
        _check_table(invoke(["list"], error="" if ordered else "no sessions"), ordered)
    elif kind == "accept" and latest:
        invoke([], latest, answer="y\n")
    elif kind == "menu" and latest:
        _check_table(invoke([], answer="list\n"), ordered)
    elif kind == "eof" and latest:
        invoke([], error="aborted")
    elif kind == "parallel":
        assert _read_pair(manager.base_path, pool) == [latest, latest]

    for _ in range(2 if kind == "repeat" else 1):
        invoke(["resume"], latest, error="" if latest else "no incomplete")
    assert manager.find_latest_incomplete() == latest
    rows = manager.list_all()
    assert [(r["id"], r["updated_at"], r["phase"], r["is_complete"]) for r in rows] == [
        (s.id, s.updated_at, s.phase.value, s.phase == Phase.complete) for s in ordered
    ]
    assert _snapshot(manager) == before


def test_resume_sequences(tmp_path, monkeypatch, chooser):
    start = monotonic()
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in range(10):
            root = tmp_path / str(seed)
            manager = SessionManager(root)
            manager._sessions_dir.mkdir(parents=True)
            monkeypatch.chdir(root)
            saved = {}
            for action in _generate(seed):
                try:
                    _step(manager, saved, action, pool, chooser)
                except AssertionError as exc:
                    failures.append((seed, action, str(exc)))
    assert monotonic() - start < 30
    assert not failures, failures[:3]
