"""The CLI accepts one as a limit, honors session intent, and rejects empty registers."""

import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Phase, Session
from constrain.session import SessionManager


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.chdir(tmp_path)
    with patch.dict(os.environ), patch("constrain.cli.ensure_api_key"), patch(
        "constrain.cli._run_engine", autospec=True
    ) as run:
        for name in list(os.environ):
            if name.startswith("CONSTRAIN_"):
                del os.environ[name]
        yield run


ROUND_LIMITS = {
    "CONSTRAIN_MIN_UNDERSTAND": "understand_min",
    "CONSTRAIN_MAX_UNDERSTAND": "understand_max",
    "CONSTRAIN_MIN_CHALLENGE": "challenge_min",
    "CONSTRAIN_MAX_CHALLENGE": "challenge_max",
}


def test_one_round_per_phase(engine: Mock) -> None:
    result = CliRunner().invoke(cli, ["new"], env=dict.fromkeys(ROUND_LIMITS, "1"))
    assert result.exit_code == 0, result.output
    engine.assert_called_once()
    config = engine.call_args.args[2]
    for field in ROUND_LIMITS.values():
        assert getattr(config, field) == 1


def test_round_limits_reach_their_engine_fields(engine: Mock) -> None:
    env = {
        "CONSTRAIN_MIN_UNDERSTAND": "3",
        "CONSTRAIN_MAX_UNDERSTAND": "7",
        "CONSTRAIN_MIN_CHALLENGE": "4",
        "CONSTRAIN_MAX_CHALLENGE": "9",
    }
    result = CliRunner().invoke(cli, ["new"], env=env)
    assert result.exit_code == 0, result.output
    engine.assert_called_once()
    config = engine.call_args.args[2]
    for name, field in ROUND_LIMITS.items():
        assert getattr(config, field) == int(env[name])


@pytest.mark.parametrize("name", ROUND_LIMITS)
def test_zero_round_limit(engine: Mock, name: str) -> None:
    result = CliRunner().invoke(cli, ["new"], env={name: "0"})
    assert result.exit_code == 1
    assert f"Invalid value for {name}: expected a positive integer" in result.output
    engine.assert_not_called()


@pytest.mark.parametrize("source", ["CONSTRAIN_MAX_TOKENS", "--max-tokens"])
@pytest.mark.parametrize("value", ["1", "0"])
def test_token_limit(engine: Mock, source: str, value: str) -> None:
    if source == "--max-tokens":
        result = CliRunner().invoke(cli, [source, value])
    else:
        result = CliRunner().invoke(cli, ["new"], env={source: value})

    if value == "1":
        assert result.exit_code == 0, result.output
        engine.assert_called_once()
        assert engine.call_args.kwargs["max_tokens"] == 1
    else:
        assert result.exit_code == 1
        assert source.lstrip("-") in result.output
        assert "positive integer" in result.output
        engine.assert_not_called()


def test_token_flag_is_forwarded_to_new(engine: Mock) -> None:
    result = CliRunner().invoke(cli, ["--max-tokens", "1", "new"])
    assert result.exit_code == 0, result.output
    engine.assert_called_once()
    assert engine.call_args.kwargs["max_tokens"] == 1


def test_explicit_prime_starts_fresh_session(engine: Mock, tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    previous = manager.create()
    manager.save(previous)
    document = tmp_path / "brief.md"
    document.write_text("Plan a garden.", encoding="utf-8")

    result = CliRunner().invoke(cli, ["--prime", str(document)])

    assert result.exit_code == 0, result.output
    assert "Resume this session?" not in result.output
    engine.assert_called_once()
    fresh = engine.call_args.args[0]
    assert fresh.id != previous.id
    assert manager.load(fresh.id) == fresh
    assert engine.call_args.kwargs["prime_paths"] == [document]


def test_show_prints_newest_completed_register(engine: Mock, tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    # Keep the ordering independent of clock resolution and directory traversal.
    with patch.object(Session, "touch"):
        for label, phase, created, updated in (
            ("orchard", Phase.complete, 2, 3),
            ("garden", Phase.complete, 1, 4),
            ("meadow", Phase.understand, 5, 6),
        ):
            session = manager.create()
            session.created_at = f"2025-01-0{created}T00:00:00+00:00"
            session.updated_at = f"2025-01-0{updated}T00:00:00+00:00"
            session.phase = phase
            session.prompt_md = f"Plan the {label}."
            session.boundary_register_yaml = f"entries:\n  - id: {label}-gate\n"
            manager.save(session)

    result = CliRunner().invoke(cli, ["show"])

    assert result.exit_code == 0, result.output
    assert "Plan the garden." in result.output
    assert "=== boundary_register.yaml ===" in result.output
    assert "entries:\n  - id: garden-gate\n" in result.output
    assert "Plan the orchard." not in result.output
    assert "orchard-gate" not in result.output
    assert "Plan the meadow." not in result.output
    assert "meadow-gate" not in result.output


def test_verify_rejects_zero_byte_register(engine: Mock, tmp_path: Path) -> None:
    (tmp_path / "boundary_register.yaml").write_bytes(b"")

    result = CliRunner().invoke(cli, ["boundary", "verify"])

    assert result.exit_code == 1
    assert "boundary_register.yaml: missing" in result.output
    assert "1 boundary error(s) found" in result.output
    engine.assert_not_called()
