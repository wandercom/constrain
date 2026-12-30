"""Exercise document priming with a scripted backend and real session storage."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Barrier, BrokenBarrierError
from time import monotonic

import pytest

from constrain.boundary import validate_boundary_register
from constrain.engine import ConversationEngine
from constrain.models import Phase, Posture
from constrain.session import SessionManager
from tests.test_boundary_register import _entry, _json_block, _sha, _side, _write

ODDS = {
    "define": 12, "consume": 12, "outside-a": 8, "outside-b": 8,
    "confirm": 6, "match": 6, "near": 7, "different": 7,
    "repeat": 6, "missing": 5, "malformed": 5, "interrupt": 5,
    "parallel": 4, "reload": 4, "start": 5,
}
assert sum(ODDS.values()) == 100

# Each tuple gives the boundary id, definition and use actually stated in a file.
DOCS = {
    "define": ("shade", "ink_code", None),
    "consume": ("shade", None, "tone_code"),
    "outside-a": ("width", None, "width_px"),
    "outside-b": ("width", None, "width_mm"),
    "confirm": ("width", None, "width_mm"),
    "match": ("shape", "shape_id", "shape_id"),
    "near": ("shape", "shape_id", "Shape-Id"),
    "different": ("shape", "shape_id", "form_id"),
    "malformed": ("bad id", "size_id", None),
}
PARTIES = {"defines": "writer", "consumes": "reader"}


def _document(root: Path, name: str) -> tuple[Path, dict]:
    key, definition, use = DOCS[name]
    folder = root.parent if name.startswith("outside") else root
    lines = [f"# {key}"]
    sides = []
    for role, value in zip(PARTIES, (definition, use)):
        if value:
            lines.append(f"{PARTIES[role]} {role} `{value}`")
            # As in BR-012, a bogus digest and a hint pointing at the title.
            hints = [] if name == "consume" else [
                {"kind": "file", "line": 1, "sha256": "0" * 64}
            ]
            sides.append(_side(PARTIES[role], role, value, hints))
    path = _write(folder, f"{name}.md", "\n".join(lines) + "\n")
    entry = _entry(key, sides, kind="field", description=key)
    return path, {"boundary_register": [entry]}


class _Script:
    def __init__(self, answers=(), barrier: Barrier | None = None) -> None:
        self.answers = iter(answers)
        self.barrier = barrier
        self.calls = []
        self.output = []

    def complete(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str:
        self.calls.append(system)
        if self.barrier:
            self.barrier.wait()
        update = next(self.answers)
        if update is None:
            raise KeyboardInterrupt
        return _json_block(update)

    def display(self, text: str) -> None:
        self.output.append(text)

    def prompt(self, prefix: str) -> str:
        if "Add document" in prefix:
            raise EOFError
        raise KeyboardInterrupt


class _Run:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True)
        (root / ".gitignore").write_text(".constrain/\n")
        self.root = root
        self.docs = {name: _document(root, name) for name in DOCS}
        self.mgr = SessionManager(root)
        self.saved = {}
        self.new()

    def new(self) -> None:
        self.session = self.mgr.create(Posture.critic)
        self.mgr.save(self.session)
        self.expected = {}
        self.last = "match"
        self.rejected = False

    def engine(self, script: _Script) -> ConversationEngine:
        return ConversationEngine(
            self.session, self.mgr, backend=script, io=script, project_root=self.root,
        )

    def prime(self, action: str, barrier: Barrier | None = None) -> None:
        name = self.last if action == "repeat" else action
        if action == "missing":
            script = _Script()
            assert self.engine(script).prime_interactive([self.root / "missing.md"]) == 0
            assert not script.calls and "not found" in script.output[0]
            return
        if action == "interrupt":
            script = _Script([None])
            before = self.session.model_dump_json()
            with pytest.raises(KeyboardInterrupt):
                self.engine(script).prime_interactive([self.docs["different"][0]])
            assert self.session.model_dump_json() == before
            return

        self.batch(name, barrier=barrier)

    def batch(self, *names: str, barrier: Barrier | None = None) -> None:
        paths, updates = zip(*(self.docs[name] for name in names))
        script = _Script(updates, barrier)
        try:
            assert self.engine(script).prime_interactive(list(paths)) == len(names)
        finally:
            # Release the other worker if priming ended before reaching the backend.
            if barrier and not script.calls:
                barrier.abort()
        assert len(script.calls) == len(names)
        for name, system, path in zip(names, script.calls, paths):
            assert system.endswith(path.read_text())
            self.remember(name)

    def remember(self, name: str) -> None:
        path, _ = self.docs[name]
        self.last = name
        if name == "malformed":
            self.rejected = True
            return
        key, definition, use = DOCS[name]
        for role, value in zip(PARTIES, (definition, use)):
            if value:
                # Only an explicit retraction removes another party's evidence.
                previous = self.expected.get((key, role))
                if path.parent == self.root or not previous or previous[0] != value:
                    self.expected[key, role] = (value, path)

    def step(self, action: str) -> dict:
        if self.session.round:
            self.new()
        if action == "reload":
            self.session = self.mgr.load(self.session.id)
        elif action == "start":
            script = _Script([{}])
            with pytest.raises(SystemExit) as exc:
                self.engine(script).run_session()
            assert exc.value.code == 0
            assert self.session.round == len(script.calls) == 1
            for entry in self.session.problem_model.boundary_register:
                for side in entry.sides:
                    assert json.dumps(side.value) in script.calls[0]
            for question in self.session.problem_model.open_questions:
                assert question in script.calls[0]
        elif action == "parallel":
            # Two projects, independent sessions. Both reads must reach the backend.
            with TemporaryDirectory(dir=self.root) as folder:
                other = _Run(Path(folder) / "second")
                barrier = Barrier(2)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    second = pool.submit(other.prime, "different", barrier)
                    self.prime("match", barrier)
                    second.result()
                assert not other.check()
        else:
            self.prime(action)
        return self.check()

    def check(self) -> dict:
        s = self.session
        assert s.phase == Phase.understand and s.round == s.understand_rounds
        assert not s.challenge_rounds and len(s.conversation) == 2 * s.round
        assert self.mgr.load(s.id) == s
        self.saved[s.id] = s.round
        listing = self.mgr.list_all()
        assert len(listing) == len(self.saved)
        assert {r["id"]: r["understand_rounds"] for r in listing} == self.saved
        assert all(r["phase"] == "understand" and not r["is_complete"] for r in listing)
        assert not list((self.root / ".constrain/sessions").glob("*.tmp"))

        pm = s.problem_model
        questions = pm.open_questions
        assert len(questions) == len(set(questions))
        assert any(q.startswith("Rejected boundary entry") for q in questions) == self.rejected
        entries = {e.id: e for e in pm.boundary_register}
        assert len(entries) == len(pm.boundary_register)
        assert set(entries) == {key for key, role in self.expected}
        findings = validate_boundary_register(pm.boundary_register, self.root)
        errors = {}
        for key, entry in entries.items():
            actual = {side.role: side for side in entry.sides}
            assert len(actual) == len(entry.sides)
            roles = {role for k, role in self.expected if k == key}
            codes = sorted(f.code for f in findings if f.entry_id == key and f.severity == "error")
            want = ["unverified"] if len(roles) == 1 else []
            if len(roles) == 2:
                a, b = (self.expected[key, role][0] for role in PARTIES)
                if a != b:
                    want.append("near-miss" if (a, b) == ("shape_id", "Shape-Id") else "mismatch")
            for role in roles:
                value, path = self.expected[key, role]
                if path.parent != self.root:
                    want.append("unverified")
                if role not in actual:
                    continue
                side = actual[role]
                assert (side.party, side.value) == (PARTIES[role], value)
                prefix = f"Boundary {key}: {side.party} ({role})"
                qs = [q for q in questions if q.startswith(prefix)]
                if path.parent == self.root:
                    assert not qs and len(side.records) == 1
                    rec = side.records[0]
                    lines = path.read_text().splitlines()
                    line = next(i for i, text in enumerate(lines, 1) if f"`{value}`" in text)
                    assert (rec.path, rec.line) == (path.name, line)
                    assert rec.sha256 == _sha(path)
                else:
                    assert not side.records and len(qs) == 1 and "UNVERIFIED" in qs[0]
                    if json.dumps(value) not in qs[0] or any(
                        other != value and json.dumps(other) in qs[0]
                        for other in ("width_px", "width_mm")
                    ):
                        errors["old-question"] = f"current {value}, question {qs[0]}"
            counterpart = [q for q in questions if q.startswith(f"Boundary {key}: counterpart")]
            if (set(actual) != roles or codes != sorted(want)
                    or len(counterpart) != int(len(roles) == 1)):
                reason = "lost-side" if set(actual) != roles else "verification"
                errors[reason] = (
                    f"{key} expected {sorted(want)}, got {codes}, sides {list(actual)}, {counterpart}"
                )
        return errors


@pytest.mark.parametrize("order", [("define", "consume"), ("consume", "define")])
def test_opposing_documents(tmp_path: Path, order: tuple[str, str]) -> None:
    run = _Run(tmp_path / "project")
    run.batch(*order)
    assert not run.check()
    assert not run.step("start")


@pytest.mark.parametrize("order", [("outside-a", "outside-b"), ("outside-b", "outside-a")])
def test_changed_unverified_literal(tmp_path: Path, order: tuple[str, str]) -> None:
    run = _Run(tmp_path / "project")
    run.batch(*order)
    assert not run.check()
    assert not run.step("start")


def test_verification_clears_current_question(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    for action in ("outside-a", "outside-b", "reload", "confirm"):
        assert not run.step(action)


def test_repeated_documents_preserve_evidence(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    for action in ("define", "repeat", "outside-b", "repeat", "confirm", "outside-b", "reload"):
        assert not run.step(action)


def test_interrupted_priming(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    for action in ("match", "outside-a", "interrupt", "reload", "repeat"):
        assert not run.step(action)


def test_interrupt_during_second_document(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    first, update = run.docs["define"]
    second, _ = run.docs["consume"]
    script = _Script([update, None])
    with pytest.raises(KeyboardInterrupt):
        run.engine(script).prime_interactive([first, second])
    assert len(script.calls) == 2
    run.remember("define")
    assert not run.check()
    for action in ("reload", "repeat", "consume"):
        assert not run.step(action)


def test_missing_document(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    for action in ("define", "missing", "reload"):
        assert not run.step(action)


def test_malformed_entry(tmp_path: Path) -> None:
    run = _Run(tmp_path / "project")
    for action in ("define", "malformed", "repeat", "reload"):
        assert not run.step(action)


@pytest.mark.parametrize("delay", [0, 6])
def test_parallel_worker_delay(tmp_path: Path, delay: int) -> None:
    class SimulatedBarrier(Barrier):
        arrivals = 0

        def wait(self, timeout: float | None = None) -> int:
            self.arrivals += 1
            if timeout is not None and delay > timeout:
                raise BrokenBarrierError
            return 0

    run = _Run(tmp_path / "project")
    barrier = SimulatedBarrier(2)
    run.prime("match", barrier)
    assert barrier.arrivals == 1
    assert not run.check()


def test_document_sequences(tmp_path: Path) -> None:
    start = monotonic()
    failures = {}
    for seed in range(10):
        run = _Run(tmp_path / str(seed) / "project")
        actions = Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for index, action in enumerate(actions, 1):
            for fault, detail in run.step(action).items():
                failures.setdefault(fault, (seed, index, action, detail))
    assert monotonic() - start < 30
    assert not failures
