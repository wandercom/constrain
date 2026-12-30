"""constrain new must identify unusable config files and leave them untouched."""

import random
from pathlib import Path

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.keyconfig import ANTHROPIC_API_KEY_ENV_OVERRIDE, CONFIG_KEY

_INVALID_UTF8 = b"\xff"
_LARGE_INTEGER = f"{CONFIG_KEY} = ".encode() + b"9" * 5000
_OVERRIDE_KEY = "TEST_OVERRIDE_KEY"


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("CONSTRAIN_BACKEND", "anthropic")
    for name in ("ANTHROPIC_API_KEY", _OVERRIDE_KEY, ANTHROPIC_API_KEY_ENV_OVERRIDE):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "constrain" / "config.toml"
    path.parent.mkdir()
    return path


def _check_new(path: Path, data: bytes | None, override: bool = False) -> None:
    if data is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(data)

    env = {ANTHROPIC_API_KEY_ENV_OVERRIDE: _OVERRIDE_KEY if override else None}
    result = CliRunner().invoke(cli, ["new"], env=env)
    if data is None:
        assert not path.exists()
    else:
        assert path.read_bytes() == data
    assert result.exit_code != 0, result.output
    if override or not data:
        key = _OVERRIDE_KEY if override else "ANTHROPIC_API_KEY"
        assert f"No Anthropic API key set. Export {key}" in result.output
    else:
        assert str(path) in result.output, result.output


@pytest.mark.parametrize("data", [_INVALID_UTF8, _LARGE_INTEGER], ids=["utf8", "integer"])
def test_unreadable_config_names_file(config_file: Path, data: bytes) -> None:
    _check_new(config_file, data)


@pytest.mark.parametrize("seed", range(10))
def test_config_sequence(config_file: Path, seed: int) -> None:
    actions = {
        "missing": (None, False),
        "empty": (b"", False),
        "syntax": (b"[", False),
        "wrong type": (f"{CONFIG_KEY} = 3".encode(), False),
        "utf8": (_INVALID_UTF8, False),
        "integer": (_LARGE_INTEGER, False),
        "override utf8": (_INVALID_UTF8, True),
        "override integer": (_LARGE_INTEGER, True),
    }
    sequence = random.Random(seed).choices(
        list(actions), weights=[2, 2, 1, 1, 3, 3, 2, 2], k=50
    )
    # Exercise the entire sequence even when an early diagnostic lacks the path.
    failures = {}
    for step, action in enumerate(sequence, start=1):
        try:
            _check_new(config_file, *actions[action])
        except AssertionError as exc:
            failures.setdefault(action, f"step {step} ({action}): {str(exc).splitlines()[0]}")
    if failures:
        pytest.fail("\n".join(failures.values()))
