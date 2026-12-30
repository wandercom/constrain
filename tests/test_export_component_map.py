"""Baton exports follow the latest completed component map across edits and retries."""

from collections import Counter
from contextlib import chdir
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from time import monotonic
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from constrain.archive import list_archived_sessions
from constrain.cli import cli
from constrain.models import Phase, Posture, Session
from constrain.session import SessionManager

TARGET = Path("baton.yaml")
ARCHIVE = Path(".constrain/archive")
ODDS = {
    "rename": 14,
    "swap": 8,
    "redirect": 8,
    "toggle": 5,
    "draft": 5,
    "truncated": 5,
    "absent": 4,
    "bad-edge": 4,
    "export": 20,
    "mixed-case": 8,
    "twice": 6,
    "wrong-format": 5,
    "interrupt": 4,
    "overlap": 4,
}
INVALID = {"truncated": "components: [", "absent": "", "bad-edge": "edges: [42]"}


class _History:
    def __init__(self) -> None:
        self.manager = SessionManager(Path.cwd())
        self.names = ["unit-a", "unit-b", "unit-c"]
        self.links = [(0, 1, "tcp"), (1, 2, "tcp")]
        self.sessions: dict[str, bytes] = {}
        self.source: dict | None = None
        self.current: bytes | None = None
        self.archived: dict[str, bytes] = {}
        self.exports: list[tuple[dict, bytes]] = []

    def _map(self, sid: str) -> dict:
        nodes = []
        for i, name in enumerate(self.names):
            tier = ["PUBLIC", "AUTH", "PII"][i]
            nodes.append({
                "name": name,
                "description": f"stage {i}",
                "type": "worker",
                "port": 8100 + i,
                "protocol": "tcp",
                "data_access": {
                    "reads": [tier],
                    "writes": ["PUBLIC"] if i == 0 else [],
                    "rationale": f"process batch {i}",
                },
                "authority": {"domains": [], "rationale": None},
                "dependencies": [self.names[b] for a, b, _ in self.links if a == i],
                "constraints": [],
            })
        edges = [
            {"from": self.names[a], "to": self.names[b], "protocol": protocol, "description": "batch"}
            for a, b, protocol in self.links
        ]
        return {
            "version": "1.0",
            "generated_by": "constrain",
            "session_id": sid,
            "components": nodes,
            "edges": edges,
        }

    def save(self, action: str) -> None:
        n = len(self.sessions) + 1
        sid = f"map-{n}"
        if action in ("rename", "overlap"):
            self.names[n % 3] = f"part-{n}"
        elif action == "swap":
            self.names[0], self.names[2] = self.names[2], self.names[0]
        elif action == "redirect":
            self.links[0] = (0, 3 - self.links[0][1], "tcp")
        elif action == "toggle":
            if len(self.links) == 2:
                self.links.pop()
            else:
                self.links.append((1, 2, "tcp"))

        graph = self._map(sid)
        phase = Phase.understand if action == "draft" else Phase.complete
        content = INVALID[action] if action in INVALID else yaml.safe_dump(graph, sort_keys=False)
        # Export sorts by updated_at, so give each save a distinct time in action order.
        with patch("constrain.models.datetime") as clock:
            clock.now.return_value = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=n)
            session = Session(id=sid, posture=Posture.critic, phase=phase, component_map_yaml=content)
            self.manager.save(session)
        self.sessions[sid] = session.model_dump_json(indent=2).encode()
        if phase == Phase.complete:
            self.source = None if action in INVALID else graph

    def export(self, action: str) -> None:
        source = self.source
        args = ["export", "--format", "baton"]
        if action == "mixed-case":
            args = ["export", "-f", "BaToN"]
        elif action == "wrong-format":
            args[-1] = "invalid"

        load = SessionManager.load
        loaded = False

        def load_snapshot(manager: SessionManager, session_id: str) -> Session:
            nonlocal loaded
            session = load(manager, session_id)
            loaded = True
            if action == "interrupt":
                raise KeyboardInterrupt
            if action == "overlap":
                self.save("overlap")
            return session

        with patch.object(SessionManager, "load", load_snapshot):
            result = CliRunner().invoke(cli, args)
        if source is not None and action in ("interrupt", "overlap"):
            assert loaded
        if source is None or action in ("wrong-format", "interrupt"):
            assert result.exit_code != 0
        else:
            assert result.exit_code == 0, result.output
            if self.current is not None:
                new = {d.name for d in ARCHIVE.glob("*")} - self.archived.keys()
                assert len(new) == 1
                self.archived[new.pop()] = self.current
            self.current = TARGET.read_bytes()
            self.exports.append((source, self.current))
        self.check_storage()

    def check_storage(self) -> None:
        sessions = {p.stem: p.read_bytes() for p in Path(".constrain/sessions").glob("*.json")}
        assert sessions == self.sessions
        assert (TARGET.read_bytes() if TARGET.exists() else None) == self.current
        assert {p.parent.name: p.read_bytes() for p in ARCHIVE.glob("*/baton.yaml")} == self.archived
        listing = {row["slug"]: row["files"] for row in list_archived_sessions(ARCHIVE)}
        assert listing == {slug: [TARGET.name] for slug in self.archived}


def _check_export(graph: dict, data: bytes) -> None:
    output = yaml.safe_load(data)
    keys = ("from", "to", "protocol")
    expected = Counter(tuple(edge[k] for k in keys) for edge in graph["edges"])
    assert Counter(tuple(edge[k] for k in keys) for edge in output["edges"]) == expected

    nodes = {node["name"]: node for node in output["nodes"]}
    assert len(nodes) == len(output["nodes"]) == len(graph["components"])
    for component in graph["components"]:
        node = nodes[component["name"]]
        for field in ("type", "port", "protocol", "data_access"):
            assert node.get(field) == component[field], (component["name"], field)


@pytest.fixture
def history(tmp_path, monkeypatch) -> _History:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    return _History()


@pytest.mark.parametrize("shift_ms", [-50, 50])
def test_history_save_order_survives_clock_shift(history, shift_ms):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with patch("constrain.models.datetime") as clock:
        clock.now.return_value = start
        history.save("rename")
        clock.now.return_value = start + timedelta(milliseconds=shift_ms)
        history.save("truncated")
    history.export("export")
    assert not TARGET.exists()


def test_rename_then_export(history):
    history.save("rename")
    history.export("export")
    _check_export(*history.exports[0])


def test_parallel_connections_after_rename_and_retry(history):
    history.links.extend([(0, 1, "grpc"), (0, 1, "tcp")])
    history.save("rename")
    history.export("export")
    history.export("export")
    for graph, data in history.exports:
        _check_export(graph, data)


@pytest.mark.parametrize("action", ["draft", "truncated", "absent", "bad-edge", "wrong-format", "interrupt"])
def test_failed_export_preserves_target_and_sessions(history, action):
    history.current = b"previous export\n"
    TARGET.write_bytes(history.current)
    if action != "draft":
        history.save("rename")
    if action in INVALID or action == "draft":
        history.save(action)
        action = "export"
    history.export(action)
    assert not ARCHIVE.exists()


def test_seeded_export_histories(tmp_path, monkeypatch):
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    start = monotonic()
    exports = []
    for seed in range(14, 24):
        directory = tmp_path / str(seed)
        directory.mkdir()
        with chdir(directory):
            history = _History()
            for action in Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50):
                if action in INVALID or action in ("rename", "swap", "redirect", "toggle", "draft"):
                    history.save(action)
                    history.check_storage()
                else:
                    if action == "twice":
                        history.export("export")
                    history.export(action)
            exports.extend(history.exports)

    # Exercise all 500 actions even when the first export loses a field.
    for graph, data in exports:
        _check_export(graph, data)
    assert monotonic() - start < 30
