"""The user-visible list ID is a usable input to the resume command."""

from click.testing import CliRunner

from constrain.cli import cli
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager


def test_list_prints_complete_copyable_session_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    monkeypatch.setenv("CONSTRAIN_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-not-a-real-key")
    identities = (
        "abc12345-1111-2222-3333-444444444444",
        "abc12345-1111-2222-3333-555555555555",
    )
    for identity in identities:
        SessionManager(tmp_path).save(Session(id=identity, posture=Posture.critic, phase=Phase.complete))

    runner = CliRunner()
    listing = runner.invoke(cli, ["list"])
    assert listing.exit_code == 0
    displayed_ids = [line.split()[0] for line in listing.output.splitlines() if line.startswith("abc12345")]
    assert set(displayed_ids) == set(identities)
    for displayed_id in displayed_ids:
        # A completed session is resolved locally; it never invokes a backend.
        result = runner.invoke(cli, ["resume", displayed_id])
        assert result.exit_code != 0
        assert "already completed" in result.output
        assert "not found" not in result.output
