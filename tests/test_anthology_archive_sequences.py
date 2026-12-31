"""An interrupted move must preserve the anthology and its last complete edition."""

from collections.abc import Iterator
from itertools import count
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch

import pytest
import yaml

from constrain.archive import (
    archive_artifacts,
    list_archived_sessions,
    load_archived_artifacts,
)
from constrain.engine import ConversationEngine
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager
from constrain.synthesizer import write_artifacts

FILES = ["prompt.md", "constraints.yaml"]


@pytest.fixture
def anthology_metadata() -> Iterator[None]:
    # Distinct strings keep field swaps visible without consulting the clock.
    with patch("constrain.models.datetime") as clock:
        clock.now.return_value.isoformat.side_effect = (f"marker-{i}" for i in count())
        yield


def _interview(manager: SessionManager, session: Session, answers: list[str]) -> None:
    io = Mock()
    io.prompt.side_effect = [*answers, EOFError()]
    engine = ConversationEngine(session, manager, backend=Mock(), io=io)
    questions = ["Add another chapter?"] * len(answers)
    if not session.conversation:
        questions.insert(0, "What is the first chapter?")
        questions[-1] = "Optional dedication?"
    with patch.object(engine, "_call_api", side_effect=questions):
        engine._run_phase(Phase.understand)

    chapters = [m.content for m in session.conversation if m.role == "user"][1:]
    session.prompt_md = "# Anthology\n\n" + "\n\n".join(chapters)
    session.constraints_yaml = yaml.safe_dump({"constraints": chapters})


def _save_and_resume(manager: SessionManager, session: Session, chapters: list[str]) -> Session:
    expected = session.model_dump(exclude={"updated_at"})
    for _ in range(2):
        manager.save(session)
        session = manager.load(session.id)
        assert session.model_dump(exclude={"updated_at"}) == expected
        assert manager.find_latest_incomplete() == session
        assert manager.list_all() == [{
            "id": session.id,
            "phase": "understand",
            "posture": Posture.collaborator.value,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "understand_rounds": len(chapters) + 1,
            "challenge_rounds": 0,
            "is_complete": False,
        }]
        assert session.prompt_md == "# Anthology\n\n" + "\n\n".join(chapters)
        assert yaml.safe_load(session.constraints_yaml) == {"constraints": chapters}
    return session


def _render(root: Path, session: Session) -> dict[str, str]:
    write_artifacts(session.prompt_md, session.constraints_yaml, root)
    contents = {name: (root / name).read_text(encoding="utf-8") for name in FILES}
    assert contents == {
        "prompt.md": session.prompt_md,
        "constraints.yaml": session.constraints_yaml,
    }
    return contents


def _interrupt(root: Path, archive: Path) -> None:
    rename = Path.rename
    calls = 0

    def interrupted(path: Path, target: Path) -> Path:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("interrupted archive move")
        return rename(path, target)

    with patch.object(Path, "rename", interrupted):
        with pytest.raises(OSError, match="interrupted archive move"):
            archive_artifacts(root, FILES, archive)


def test_interrupted_first_archive_is_invisible(tmp_path: Path) -> None:
    archive = tmp_path / ".constrain" / "archive"
    write_artifacts("# Anthology", "constraints: []", tmp_path)
    _interrupt(tmp_path, archive)
    assert load_archived_artifacts(archive) == {}
    assert list_archived_sessions(archive) == []
    assert (tmp_path / "prompt.md").read_bytes() == b"# Anthology"
    assert (tmp_path / "constraints.yaml").read_bytes() == b"constraints: []"


@pytest.mark.parametrize("reverse_after_snapshot", [False, True])
def test_archive_listing_survives_interruption(tmp_path: Path, reverse_after_snapshot: bool) -> None:
    archive = tmp_path / ".constrain" / "archive"
    write_artifacts("# Anthology", "constraints: []", tmp_path)
    earlier, _ = archive_artifacts(tmp_path, FILES, archive)
    assert earlier is not None
    iterdir = Path.iterdir
    reads = 0

    def entries(path: Path) -> Iterator[Path]:
        nonlocal reads
        if path != earlier:
            return iterdir(path)
        reads += 1
        return iter(sorted(iterdir(path), reverse=reverse_after_snapshot and reads > 3))

    with patch.object(Path, "iterdir", entries):
        assert load_archived_artifacts(archive) == {
            "prompt.md": "# Anthology",
            "constraints.yaml": "constraints: []",
        }
        listing = list_archived_sessions(archive)
        assert listing == [{"slug": earlier.name, "path": earlier, "files": sorted(FILES)}]
        write_artifacts("# Anthology\n\nEcho", "constraints: [Echo]", tmp_path)
        _interrupt(tmp_path, archive)
        assert list_archived_sessions(archive) == listing


@pytest.mark.usefixtures("anthology_metadata")
def test_anthology_resume_uses_stable_metadata(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.create(Posture.collaborator)
    chapters = ['## Echo\n\n"At the pier,\nthe tide returned."']
    _interview(manager, session, chapters)
    resumed = _save_and_resume(manager, session, chapters)
    assert resumed.prompt_md == "# Anthology\n\n" + chapters[0]
    assert resumed.created_at == "marker-0"
    assert resumed.updated_at.startswith("marker-")
    assert all(message.timestamp.startswith("marker-") for message in resumed.conversation)


@pytest.mark.usefixtures("anthology_metadata")
@pytest.mark.parametrize("seed", range(10))
def test_anthology_archive_sequence(tmp_path: Path, seed: int) -> None:
    rng = Random(seed)
    chapters = [
        f'## Echo\n\n"At the {place},\nthe tide returned."'
        for place in rng.sample(["reef", "pier", "cove", "inlet", "bay"], rng.randint(2, 5))
    ]
    manager = SessionManager(tmp_path)
    session = manager.create(Posture.collaborator)
    _interview(manager, session, chapters)
    session = _save_and_resume(manager, session, chapters)
    first = _render(tmp_path, session)
    archive = tmp_path / ".constrain" / "archive"
    earlier, _ = archive_artifacts(tmp_path, FILES, archive)
    assert earlier is not None
    assert load_archived_artifacts(archive) == first
    listing = list_archived_sessions(archive)
    assert [entry["path"] for entry in listing] == [earlier]

    extra = '## Echo\n\n"At dusk,\nthe sea fell silent."'
    _interview(manager, session, [extra])
    chapters.append(extra)
    session = _save_and_resume(manager, session, chapters)
    current = _render(tmp_path, session)
    for _ in range(rng.randint(2, 4)):
        _interrupt(tmp_path, archive)
        assert load_archived_artifacts(archive, earlier.name) == first
        originals = {
            name: (tmp_path / name).read_bytes()
            for name in FILES if (tmp_path / name).is_file()
        }
        assert (originals, list_archived_sessions(archive), load_archived_artifacts(archive)) == (
            {name: text.encode("utf-8") for name, text in current.items()},
            listing,
            first,
        )
        assert manager.load(session.id) == session

    latest, _ = archive_artifacts(tmp_path, FILES, archive)
    assert latest is not None and latest != earlier
    assert load_archived_artifacts(archive, latest.name) == current
    assert load_archived_artifacts(archive, earlier.name) == first
    assert all(not (tmp_path / name).exists() for name in FILES)
