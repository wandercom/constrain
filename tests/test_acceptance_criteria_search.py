"""Search saved interviews by the criteria still active after each update."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from random import Random
from threading import Barrier
from time import monotonic
from unittest.mock import Mock, patch
from uuid import UUID

import pytest

from constrain.engine import ConversationEngine
from constrain.mcp_server import ConstrainMCPServer
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager

ODDS = {
    "add": 18,
    "retract": 9,
    "replace": 7,
    "duplicate": 7,
    "truncated": 6,
    "interrupt": 6,
    "wrong": 4,
    "exact": 10,
    "case": 9,
    "fragment": 7,
    "miss": 5,
    "repeat": 6,
    "parallel": 6,
}
TEXT = ("Latch holds", "Café stays dry", "Gap ≤ 3 mm", "Fit [A+B]")
IDS = tuple(str(UUID(int=i, version=4)) for i in range(1, 5))


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.glob("*")}


def _interrupt(manager: SessionManager, session: Session, item: object) -> None:
    update = {"problem_model_update": {"acceptance_criteria": [item]}}
    backend = Mock()
    backend.complete.return_value = f"Review.\n```json\n{json.dumps(update)}\n```"
    io = Mock()
    # A resumed interview first asks for the pending answer.
    inputs = ["Continue."] if session.conversation else []
    io.prompt.side_effect = [*inputs, KeyboardInterrupt()]
    engine = ConversationEngine(
        session, manager, backend=backend, io=io, project_root=manager.base_path
    )
    with pytest.raises(SystemExit) as exc:
        engine.run_session()
    assert exc.value.code == 0
    backend.complete.assert_called_once()


class _Store:
    def __init__(self, root: Path) -> None:
        root.mkdir()
        (root / ".gitignore").write_text(".constrain/\n", encoding="utf-8")
        self.folder = root / ".constrain" / "sessions"
        self.manager = SessionManager(root)
        self.server = ConstrainMCPServer(root)
        self.expected: dict[str, list[str]] = {}

    def step(self, kind: str, slot: int, index: int) -> None:
        sid, text = IDS[slot], TEXT[index]
        query = text
        if kind == "truncated":
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "partial.json").write_bytes(b'{"id":')
        elif kind in {"interrupt", "wrong"}:
            eligible = [
                key for key, items in self.expected.items() if items and key != IDS[-1]
            ]
            if eligible:
                sid = eligible[slot % len(eligible)]
                items = self.expected[sid]
                query = items[0]
                item = {"text": text} if kind == "wrong" else text
                _interrupt(self.manager, self.manager.load(sid), item)
                if kind == "interrupt" and text not in items:
                    items.append(text)
        elif kind in {"add", "duplicate", "replace", "retract"}:
            if sid in self.expected:
                session = self.manager.load(sid)
            else:
                session = Session(id=sid, posture=Posture.critic)
                session.problem_model.system_description = "Plain panel " * (20 if slot else 1)
                if sid == IDS[-1]:
                    session.phase = Phase.complete
                self.expected[sid] = []
            items = self.expected[sid]
            update: dict = {}
            if kind in {"retract", "replace"}:
                query = items[index % len(items)] if items else text
                update["remove"] = {"acceptance_criteria": [query]}
                if query in items:
                    items.remove(query)
            if kind != "retract":
                update["acceptance_criteria"] = [text] * (2 if kind == "duplicate" else 1)
                if text not in items:
                    items.append(text)
            session.problem_model.apply_update(update)
            self.manager.save(session)
        elif kind == "case":
            query = text.swapcase()
        elif kind == "fragment":
            query = text[1:-1]
        elif kind == "miss":
            query = text + "?!"
        self.check(query, kind)

    def check(self, query: str, kind: str) -> None:
        before = _snapshot(self.folder)
        search = self.server.tool_search_sessions
        if kind == "parallel":
            barrier = Barrier(2)

            def read() -> dict:
                barrier.wait()
                return search(query)

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(read) for _ in range(2)]
                first, second = [future.result() for future in futures]
            assert first == second
        else:
            first = search(query)
            if kind == "repeat":
                assert search(query) == first

        for term in dict.fromkeys((query, *TEXT)):
            result = first if term == query else search(term)
            expected = sorted(
                sid for sid, items in self.expected.items()
                if any(term.lower() in item.lower() for item in items)
            )
            assert result["query"] == term
            assert sorted(row["id"] for row in result["matches"]) == expected, term
            assert result["count"] == len(expected)
            for row in result["matches"]:
                record = json.loads(before[f"{row['id']}.json"])
                assert row["updated_at"] == record["updated_at"]
                assert row["phase"] == record["phase"]
                description = record["problem_model"]["system_description"]
                assert row["system_description"] == description[:200]

        assert _snapshot(self.folder) == before
        listing = self.server.tool_list_sessions()
        assert sorted(row["id"] for row in listing["sessions"]) == sorted(self.expected)
        assert listing["count"] == len(self.expected)
        for sid, items in self.expected.items():
            assert self.manager.load(sid).problem_model.acceptance_criteria == items


@pytest.fixture(autouse=True)
def model_clock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    ticks = count()
    clock = Mock()
    clock.now.side_effect = lambda tz: datetime(2025, 1, 1, tzinfo=tz) + timedelta(
        seconds=next(ticks)
    )
    monkeypatch.setattr("constrain.models.datetime", clock)
    return clock


@pytest.fixture
def store(tmp_path: Path) -> _Store:
    interviews = _Store(tmp_path / "project")
    interviews.step("add", 0, 0)
    return interviews


def test_interrupted_object_keeps_prior_match(store: _Store) -> None:
    store.step("wrong", 2, 1)


def test_interrupted_object_keeps_interview_resumable(store: _Store) -> None:
    manager = store.manager
    _interrupt(manager, manager.load(IDS[0]), {"text": TEXT[1]})
    resumed = manager.load(IDS[0])
    assert resumed.phase != Phase.complete
    assert resumed.problem_model.acceptance_criteria == [TEXT[0]]
    _interrupt(manager, resumed, TEXT[2])
    store.expected[IDS[0]].append(TEXT[2])
    store.check(TEXT[0], "repeat")


def test_truncated_neighbor_keeps_prior_match(store: _Store) -> None:
    store.step("truncated", 0, 0)


def test_multiple_matching_criteria_return_one_row_per_interview(store: _Store) -> None:
    store.step("duplicate", 0, 1)
    store.step("add", 3, 1)
    store.check("S", "parallel")


def test_parallel_search_waits_for_both_readers(store: _Store) -> None:
    with patch(f"{__name__}.Barrier", wraps=Barrier) as barrier:
        store.check(TEXT[0], "parallel")
        barrier.assert_called_once_with(2)


def test_repeated_search_preserves_saved_update(store: _Store, model_clock: Mock) -> None:
    model_clock.now.side_effect = None
    model_clock.now.return_value = datetime.fromisoformat("2025-01-02T00:00:00+00:00")
    store.step("wrong", 2, 1)
    store.check(TEXT[0], "repeat")
    row = store.server.tool_search_sessions(TEXT[0])["matches"][0]
    assert row["updated_at"] == store.manager.load(IDS[0]).updated_at
    assert row["updated_at"] == model_clock.now.return_value.isoformat()


def test_seeded_search_sequences(tmp_path: Path) -> None:
    start = monotonic()
    failures = []
    for seed in range(10):
        rng = Random(seed)
        interviews = _Store(tmp_path / str(seed))
        for step in range(50):
            kind = rng.choices(list(ODDS), list(ODDS.values()))[0]
            slot, index = rng.randrange(4), rng.randrange(4)
            try:
                interviews.step(kind, slot, index)
            except (AssertionError, ValueError) as exc:
                failures.append(f"{seed=} {step=} {kind=} {slot=} {index=}: {exc}")
                # Continue the remaining draws without reusing a corrupted store.
                interviews = _Store(tmp_path / f"{seed}-{step}")
    assert monotonic() - start < 30
    assert not failures, "\n".join(failures)
