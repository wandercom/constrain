"""Same-name interviews stay retrievable and keep their original attribution."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from time import monotonic
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from constrain import cli
from constrain.archive import (
    archive_artifacts,
    list_archived_sessions,
    load_archived_artifacts,
)

NAMES = ["prompt.md", "constraints.yaml"]
ODDS = {
    "save": 20,
    "partial": 10,
    "retry": 5,
    "list": 10,
    "first": 8,
    "repeat": 10,
    "latest": 10,
    "missing": 7,
    "interrupt": 5,
    "pair": 5,
    "writers": 5,
    "during": 5,
}


def _slug(number: int) -> str:
    return "tiles" if number == 1 else f"tiles-{number}"


class _History:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.base = root / ".constrain" / "archive"
        self.saved: dict[str, dict[str, str]] = {}
        self.number = 0
        self.runner = CliRunner()

    def save(self, partial: bool = False) -> None:
        self.number += 1
        source = self.root / str(self.number)
        source.mkdir()
        files = {"prompt.md": f"# System: Tiles\n\nRevision {self.number}\n"}
        if not partial:
            files["constraints.yaml"] = f"system: Tiles\nrevision: {self.number}\n"
        for name, text in files.items():
            (source / name).write_text(text, encoding="utf-8")

        dest, moved = archive_artifacts(source, NAMES, self.base)
        assert dest is not None
        assert not list(source.iterdir())
        assert moved == [(source / name, dest / name) for name in files]
        assert dest == self.base / _slug(len(self.saved) + 1)
        self.saved[dest.name] = files
        # Give completed saves distinct mtimes even on coarse filesystems.
        stamp = 1700000000 + len(self.saved)
        os.utime(dest, (stamp, stamp))

    def writers(self) -> None:
        mkdir = Path.mkdir
        pending = True

        def interleave(path, *args, **kwargs):
            nonlocal pending
            if pending and path.parent == self.base:
                # Let a second caller claim the chosen name before mkdir.
                pending = False
                self.save()
                self.check()
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", interleave):
            self.save()
        assert not pending

    def during(self) -> None:
        latest = next(reversed(self.saved), None)
        engine = Mock()
        read_text = Path.read_text
        remaining = set(self.saved[latest]) if latest else set()

        def read_then_save(path, *args, **kwargs):
            text = read_text(path, *args, **kwargs)
            if latest and path.parent == self.base / latest and path.name in remaining:
                remaining.remove(path.name)
                if not remaining:
                    self.save()
            return text

        def capture(path: Path, source_label: str) -> dict:
            assert latest is not None
            text = path.read_text(encoding="utf-8")
            for content in self.saved[latest].values():
                assert content in text
            assert source_label == f"Prior context (.constrain/archive/{latest})"
            return {"extracted_count": 0}

        engine.prime_with_document.side_effect = capture
        with (
            patch.object(cli.kindex, "is_available", return_value=False),
            patch.object(Path, "read_text", read_then_save),
        ):
            cli._auto_prime_previous(engine, self.root)
        assert not remaining
        if latest is None:
            engine.prime_with_document.assert_not_called()
            self.save()
        else:
            engine.prime_with_document.assert_called_once()

    def show(self, key: str) -> None:
        files = self.saved.get(key, {})
        assert load_archived_artifacts(self.base, key) == files
        result = self.runner.invoke(cli.cmd_archive, ["show", key])
        if files:
            assert result.exit_code == 0
            assert result.output == "".join(
                f"=== {name} ===\n\n{text}\n\n" for name, text in sorted(files.items())
            )
        else:
            assert result.exit_code != 0
            assert "No archived session" in result.output

    def check(self) -> None:
        keys = list(reversed(self.saved))
        dirs = set(self.base.iterdir()) if self.base.exists() else set()
        assert dirs == {self.base / key for key in keys}
        rows = list_archived_sessions(self.base)
        assert [row["slug"] for row in rows] == keys
        for row, key in zip(rows, keys, strict=True):
            directory = self.base / key
            files = self.saved[key]
            assert row["path"] == directory
            assert sorted(row["files"]) == sorted(files)
            assert {p.name: p.read_bytes() for p in directory.iterdir()} == {
                name: text.encode() for name, text in files.items()
            }
            assert load_archived_artifacts(self.base, key) == files
        newest = self.saved[keys[0]] if keys else {}
        assert load_archived_artifacts(self.base) == newest
        assert load_archived_artifacts(self.base, "tiles-99") == {}

    def act(self, action: str, pick: int) -> None:
        key = _slug(1 + pick % max(1, len(self.saved)))
        latest = next(reversed(self.saved), "tiles")
        if action in ("save", "partial"):
            self.save(action == "partial")
        elif action == "retry":
            assert archive_artifacts(self.root, NAMES, self.base) == (None, [])
        elif action == "list":
            result = self.runner.invoke(cli.cmd_archive, ["list"] if pick % 2 else [])
            assert result.exit_code == 0
            if self.saved:
                assert [line.split(maxsplit=2) for line in result.output.splitlines()[2:]] == [
                    [k, str(len(self.saved[k])), str(self.base / k)] for k in reversed(self.saved)
                ]
            else:
                assert "No archived sessions" in result.output
        elif action == "first":
            self.show("tiles")
        elif action == "latest":
            assert load_archived_artifacts(self.base) == self.saved.get(latest, {})
        elif action == "repeat":
            self.show(key)
            self.show(key)
        elif action == "missing":
            self.show("tiles-99")
        elif action == "interrupt":
            if self.saved:
                with (
                    patch.object(Path, "read_text", side_effect=KeyboardInterrupt),
                    pytest.raises(KeyboardInterrupt),
                ):
                    load_archived_artifacts(self.base, key)
            self.show(key)
        elif action == "pair":
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(load_archived_artifacts, self.base, "tiles")
                newest = pool.submit(load_archived_artifacts, self.base)
                assert first.result() == self.saved.get("tiles", {})
                assert newest.result() == self.saved.get(latest, {})
        elif action == "writers":
            self.writers()
        elif action == "during":
            self.during()
        else:
            raise ValueError(action)


@pytest.fixture
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _History:
    monkeypatch.chdir(tmp_path)
    return _History(Path.cwd())


def test_overlapping_saves_preserve_both_revisions(history: _History) -> None:
    history.writers()
    history.check()
    history.show("tiles")
    history.show("tiles-2")


def test_new_save_during_retrieval_keeps_original_source(history: _History) -> None:
    history.save()
    history.during()
    history.check()


def test_interrupted_read_can_be_retried(history: _History) -> None:
    history.save()
    history.act("interrupt", 0)
    history.check()


def test_unknown_slug(history: _History) -> None:
    history.save()
    history.show("tiles-99")
    history.check()


def test_show_requires_slug(history: _History) -> None:
    history.save()
    result = history.runner.invoke(cli.cmd_archive, ["show"])
    assert result.exit_code != 0
    assert "Specify a slug" in result.output
    history.check()


def test_empty_retry_preserves_archive(history: _History) -> None:
    history.save(partial=True)
    history.act("retry", 0)
    history.check()


def test_archive_histories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = monotonic()
    for seed in range(10):
        root = tmp_path / str(seed)
        root.mkdir()
        monkeypatch.chdir(root)
        history = _History(Path.cwd())
        rng = Random(seed)
        actions = rng.choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for action in actions:
            history.act(action, rng.getrandbits(32))
            history.check()
    assert monotonic() - start < 30
