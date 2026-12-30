"""Read-only CLI reports must agree with working files and archive directories."""

import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from multiprocessing import get_context
from pathlib import Path
from random import Random

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Phase, Posture
from constrain.session import SessionManager

VALID = "constraints: []\n"
BROKEN = "constraints: ["
PROMPT = "# Earlier draft"
ACTIONS = ("delete", "truncate", "empty", "restore constraints", "restore prompt", "read")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    manager = SessionManager(tmp_path)
    session = manager.create(Posture.collaborator)
    session.phase = Phase.complete
    session.constraints_yaml = VALID
    session.prompt_md = "# Current draft\n## Trust and Authority Model\n## Component Topology\n"
    manager.save(session)
    (tmp_path / "constraints.yaml").write_text(VALID)
    (tmp_path / "prompt.md").write_text(session.prompt_md)
    archive = tmp_path / ".constrain/archive/set"
    archive.mkdir(parents=True)
    (archive / "prompt.md").write_text(PROMPT)
    return tmp_path


def _snapshot(root: Path) -> dict[Path, bytes | None]:
    return {p: p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def _reports(root: Path) -> list[tuple[int, str]]:
    runner = CliRunner()
    results = []
    with chdir(root):
        for args in (["validate"], ["archive", "list"], ["archive", "show", "set"]):
            result = runner.invoke(cli, args, catch_exceptions=False)
            results.append((result.exit_code, result.output))
    return results


def _check_reports(root: Path, reports: list[tuple[int, str]]) -> None:
    (status, validation), (listed, listing), (shown, contents) = reports
    archive = root / ".constrain/archive/set"
    assert archive.is_dir()
    populated = (archive / "prompt.md").exists()
    assert listed == 0, listing
    rows = [line.split(maxsplit=2) for line in listing.splitlines() if line.startswith("set ")]
    assert rows == [["set", str(int(populated)), str(archive)]]
    assert shown == 0, contents
    assert "no archived session" not in contents.lower()
    if populated:
        assert "=== prompt.md ===" in contents and PROMPT in contents
    else:
        assert "prompt.md" not in contents and PROMPT not in contents

    path = root / "constraints.yaml"
    text = validation.lower()
    if path.exists() and path.read_text() == VALID:
        assert status == 0 and "constraints.yaml: valid yaml" in text, validation
    else:
        assert status != 0, validation
        assert "constraints.yaml: valid yaml" not in text and "validation passed" not in text
        problem = (
            r"\b(invalid|malformed|parse|syntax)\b"
            if path.exists()
            else r"\b(missing|not found|no such file)\b"
        )
        assert any(
            re.search(r"(?<![\w.-])constraints\.yaml(?![\w.-])", line) and re.search(problem, line)
            for line in text.splitlines()
        ), validation


def _apply(root: Path, action: str) -> None:
    constraints = root / "constraints.yaml"
    prompt = root / ".constrain/archive/set/prompt.md"
    match action:
        case "delete":
            constraints.unlink(missing_ok=True)
        case "truncate":
            constraints.write_text(BROKEN)
        case "empty":
            prompt.unlink(missing_ok=True)
        case "restore constraints":
            constraints.write_text(VALID)
        case "restore prompt":
            prompt.write_text(PROMPT)
        case "read":
            pass
        case _:
            raise ValueError(action)


@pytest.mark.parametrize("action", ["delete", "truncate", "empty"])
def test_single_change(project: Path, action: str) -> None:
    before = _snapshot(project)
    _check_reports(project, _reports(project))
    with chdir(project):
        absent = CliRunner().invoke(cli, ["archive", "show", "absent"], catch_exceptions=False)
    assert absent.exit_code != 0 and "No archived session" in absent.output
    assert _snapshot(project) == before

    _apply(project, action)
    before = _snapshot(project)
    reports = _reports(project)
    assert _reports(project) == reports
    assert _snapshot(project) == before
    _check_reports(project, reports)


@pytest.mark.parametrize("action", ["delete", "truncate"])
def test_invalid_constraints_with_empty_archive(project: Path, action: str) -> None:
    original = _reports(project)
    _check_reports(project, original)
    _apply(project, "empty")
    _apply(project, action)
    _check_reports(project, _reports(project))

    _apply(project, "restore constraints")
    _apply(project, "restore prompt")
    assert _reports(project) == original


@pytest.mark.parametrize("seed", range(10))
def test_report_sequence(project: Path, seed: int) -> None:
    actions = Random(seed).choices(ACTIONS, weights=(2, 2, 2, 3, 2, 1), k=50)
    failures = []
    # CliRunner replaces global streams, so concurrent readers need separate processes.
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for step, action in enumerate(actions, 1):
            _apply(project, action)
            before = _snapshot(project)
            readers = [pool.submit(_reports, project) for _ in range(2)]
            reports = _reports(project)
            copies = [reader.result() for reader in readers]
            assert copies == [reports, reports], (seed, step, action)
            assert _snapshot(project) == before, (seed, step, action)
            try:
                _check_reports(project, reports)
            except AssertionError as error:
                # Exercise all 50 transitions even when an earlier report was stale.
                failures.append(f"seed={seed} step={step} action={action}: {error}")

    assert not failures, f"{len(failures)} inconsistent reports. First: {failures[0]}"
