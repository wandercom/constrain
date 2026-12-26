"""Regression: an invalid source must not move a current export out of place."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager


@pytest.mark.parametrize(
    ("fmt", "field", "value", "filenames"),
    [
        ("baton", "component_map_yaml", "components: [invalid", ("baton.yaml",)),
        ("pact", "prompt_md", "", ("task.md", "boundary_register.yaml")),
        ("arbiter", "trust_policy_yaml", "trust: [invalid", ("arbiter.yaml",)),
        ("ledger", "schema_hints_yaml", "field_hints: [invalid", ("schema_hints.yaml",)),
    ],
)
def test_invalid_export_preserves_current_targets(tmp_path, monkeypatch, fmt, field, value, filenames):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    SessionManager(tmp_path).save(Session(posture=Posture.critic, phase=Phase.complete, **{field: value}))
    prior = {name: f"existing synthetic export: {name}\n".encode() for name in filenames}
    for name, data in prior.items():
        Path(name).write_bytes(data)

    result = CliRunner().invoke(cli, ["export", "--format", fmt])

    assert result.exit_code != 0
    for name, data in prior.items():
        assert Path(name).read_bytes() == data
    assert not (tmp_path / ".constrain" / "archive").exists()
