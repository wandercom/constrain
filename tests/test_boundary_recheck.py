"""Recheck pinned boundary evidence through review and saved-register verification."""

import hashlib
from pathlib import Path
from random import Random
from time import monotonic

import pytest
from click.testing import CliRunner

from constrain.boundary import (
    BOUNDARY_REGISTER_FILE,
    anchor_boundary_update,
    load_boundary_register_text,
    render_boundary_register,
    validate_boundary_register,
)
from constrain.cli import cli
from constrain.engine import ConversationEngine
from constrain.models import BoundaryRegister, Phase, Posture, Session
from constrain.session import SessionManager
from tests.test_boundary_register import (
    _Backend,
    _IO,
    _entry,
    _file_record,
    _obs_record,
    _register,
    _side,
)

WEIGHTS = {
    "append": 10, "move": 7, "extend": 7, "interrupt": 6, "delete": 6,
    "replace-observation": 7, "allow": 7, "repin": 10, "restore": 12,
    "repeat": 7, "anchor": 8, "accept": 5, "edit-at-review": 8,
}
FILE, OBS, DENY = "source.txt", "capture.txt", "exclude.txt"
VALUE = "key.one"
TOKEN = VALUE.encode()
INITIAL = {FILE: b"# header\nkey.one\n", OBS: b"key.one\n", DENY: b"key.other\n"}


def _register_for(root: Path) -> dict:
    return _register(
        _entry("match", [
            _side("left", "defines", VALUE, [_file_record(root, FILE, 2)]),
            _side("right", "consumes", VALUE, [_obs_record(root, OBS, "cat source.txt")]),
        ], kind="field"),
        _entry("exclude", [
            _side("left", "presents", VALUE, [_file_record(root, FILE, 2)]),
            _side("right", "denies", "exclude", [_obs_record(root, DENY, "cat exclude.txt")]),
        ], relation="absent", kind="field"),
    )


def _snapshot(root: Path) -> dict:
    return {name: (root / name).read_bytes() for name in INITIAL if (root / name).exists()}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _expected(files: dict, pins: dict) -> list:
    # Generated lines contain exactly one identifier or a comment.
    errors = []
    for entry, side, name in [
        ("match", "left/defines", FILE), ("match", "right/consumes", OBS),
        ("exclude", "left/presents", FILE), ("exclude", "right/denies", DENY),
    ]:
        if name not in files:
            code = "missing-record"
        elif files[name] != pins[name]:
            code = "stale"
        elif name == FILE and files[name].split(b"\n")[1] != TOKEN:
            code = "line-lacks-value"
        elif name == OBS and TOKEN not in files[name].splitlines():
            code = "value-not-observed"
        elif name == DENY and TOKEN in files[name].splitlines():
            code = "absence-violated"
        else:
            continue
        errors.append((entry, side, code))
    return sorted(errors)


class _Review(_IO):
    def __init__(self, root: Path, edit: bool):
        super().__init__()
        self.root = root
        self.edit = edit
        self.reviewed = False

    def prompt(self, prefix: str) -> str:
        if "Feedback" not in prefix:
            raise EOFError
        self.reviewed = True
        if self.edit:
            with (self.root / FILE).open("ab") as stream:
                stream.write(b"# edited\n")
        return ""


class _Project:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / BOUNDARY_REGISTER_FILE
        (root / ".gitignore").write_text(".constrain/\n")
        for name, data in INITIAL.items():
            (root / name).write_bytes(data)
        self.raw = _register_for(root)
        self.pins = INITIAL.copy()
        self.save()
        self.original = self.text

    def restore(self) -> None:
        for name, data in INITIAL.items():
            (self.root / name).write_bytes(data)
        self.pins = INITIAL.copy()
        self.raw = load_boundary_register_text(self.original)
        self.save()

    def save(self) -> None:
        self.text = render_boundary_register(BoundaryRegister.model_validate(self.raw).entries)
        self.path.write_text(self.text, encoding="utf-8")

    def anchor(self) -> None:
        files = _snapshot(self.root)
        entries = load_boundary_register_text(self.original)["entries"]
        fresh, questions = anchor_boundary_update(entries, self.root, keep_observed_at=True)
        dropped = 0
        for old, new in zip(entries, fresh, strict=True):
            for side, updated in zip(old["sides"], new["sides"], strict=True):
                record = side["records"][0].copy()
                name = record["path"]
                lines = files.get(name, b"").splitlines()
                if name != DENY and TOKEN not in lines:
                    assert not updated["records"], "uncitable"
                    dropped += 1
                else:
                    record["sha256"] = _digest(files[name])
                    if name == FILE:
                        record["line"] = lines.index(TOKEN) + 1
                    assert updated["records"] == [record], "re-anchor"
        assert len(questions) == dropped, "questions"
        assert files == _snapshot(self.root), "anchor wrote evidence"

    def synthesize(self, edit: bool) -> Session:
        session = Session(posture=Posture.critic, phase=Phase.synthesize)
        session.problem_model.apply_update({"boundary_register": self.raw["entries"]})
        manager = SessionManager(self.root)
        review = _Review(self.root, edit)
        engine = ConversationEngine(
            session, manager, backend=_Backend(), io=review, project_root=self.root,
        )
        before = _expected(_snapshot(self.root), self.pins)
        engine._run_synthesis()
        saved = manager.load(session.id)
        self.check()
        assert review.reviewed == (not before)
        if edit and not before:
            assert _snapshot(self.root)[FILE] == self.pins[FILE] + b"# edited\n"
        if _expected(_snapshot(self.root), self.pins):
            assert saved.phase == Phase.synthesize
            assert not saved.boundary_register_yaml
        else:
            assert saved.phase == Phase.complete
            assert load_boundary_register_text(saved.boundary_register_yaml) == self.raw
        return saved

    def check(self) -> None:
        files = _snapshot(self.root)
        expected = _expected(files, self.pins)
        saved = load_boundary_register_text(self.path.read_text(encoding="utf-8"))
        assert saved == self.raw
        findings = validate_boundary_register(saved, self.root)
        actual = sorted((f.entry_id, f.side.split()[-1], f.code) for f in findings)
        assert actual == expected, ("findings", expected, actual)
        assert all(f.severity == "error" and f.blocking for f in findings), "severity"
        result = CliRunner().invoke(cli, ["boundary", "verify", str(self.path)])
        assert result.exit_code == (1 if expected else 0), result.output
        lines = [line.strip() for line in result.output.splitlines() if line.strip().startswith("- ")]
        assert sorted(lines) == sorted(f"- {f}" for f in findings), ("cli", lines)
        assert files == _snapshot(self.root), "verification wrote evidence"
        assert self.path.read_text(encoding="utf-8") == self.text, "verification wrote register"
        assert self.raw == saved, "verification changed pins"

    def step(self, action: str) -> None:
        source = self.root / FILE
        if action == "append":
            with source.open("ab") as stream:
                stream.write(b"# edited\n")
        elif action == "move":
            source.write_bytes(b"# header\n# moved\nkey.one\n")
        elif action == "extend":
            source.write_bytes(b"# header\nkey.one.more\n")
        elif action == "interrupt":
            source.write_bytes(b"# header\n")
        elif action == "delete":
            source.unlink(missing_ok=True)
        elif action == "replace-observation":
            (self.root / OBS).write_bytes(b"key.one.more\n")
        elif action == "allow":
            with (self.root / DENY).open("ab") as stream:
                stream.write(b"key.one\n")
        elif action == "repin":
            self.pins.update(_snapshot(self.root))
            for entry in self.raw["entries"]:
                for side in entry["sides"]:
                    record = side["records"][0]
                    record["sha256"] = _digest(self.pins[record["path"]])
            self.save()
        elif action == "restore":
            self.restore()
        elif action == "repeat":
            self.check()
        elif action == "anchor":
            self.anchor()
        elif action in ("accept", "edit-at-review"):
            self.synthesize(action == "edit-at-review")
            return
        else:
            raise ValueError(action)
        self.check()


def test_wheel_package_excludes_pytest_output():
    package = Path(__file__).resolve().parents[1] / "src" / "constrain"
    assert (package / "engine.py").is_file()
    assert not list(package.glob("pytest-of-*"))


def test_edit_at_feedback_blocks_completion(tmp_path):
    project = _Project(tmp_path)
    blocked = project.synthesize(edit=True)
    (tmp_path / FILE).write_bytes(INITIAL[FILE])
    project.check()

    manager = SessionManager(tmp_path)
    review = _Review(tmp_path, edit=False)
    engine = ConversationEngine(
        blocked, manager, backend=_Backend(), io=review, project_root=tmp_path,
    )
    engine._run_synthesis()
    completed = manager.load(blocked.id)
    assert review.reviewed
    assert completed.phase == Phase.complete
    assert load_boundary_register_text(completed.boundary_register_yaml) == project.raw


def test_unchanged_evidence_completes(tmp_path):
    _Project(tmp_path).synthesize(edit=False)


@pytest.mark.parametrize("action", [
    "append", "move", "extend", "interrupt", "delete", "replace-observation", "allow",
])
def test_changed_evidence_blocks_until_restored(tmp_path, action):
    project = _Project(tmp_path)
    project.step(action)
    project.synthesize(edit=False)
    project.step("restore")
    project.synthesize(edit=False)


@pytest.mark.parametrize("action", [
    "move", "extend", "interrupt", "delete", "replace-observation", "allow",
])
def test_refreshing_digests_cannot_repair_invalid_evidence(tmp_path, action):
    project = _Project(tmp_path)
    project.step(action)
    project.step("repin")
    project.synthesize(edit=False)


def test_boundary_recheck_sequences(tmp_path):
    start = monotonic()
    failures = []
    for seed in range(2, 12):
        root = tmp_path / str(seed)
        root.mkdir()
        project = _Project(root)
        project.check()
        actions = Random(seed).choices(list(WEIGHTS), list(WEIGHTS.values()), k=50)
        for step, action in enumerate(actions, 1):
            try:
                project.step(action)
            except AssertionError as error:
                failures.append(f"seed={seed} step={step} {action}: {error}")
    assert monotonic() - start < 30
    assert not failures, "\n".join(failures)
