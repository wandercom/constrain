"""Work groups respect conflicts, all prerequisites, and declaration limits."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from constrain.work_groups import plan

COMPONENTS = {
    "components": [
        {"id": "base", "dependencies": []},
        {"id": "middle", "dependencies": ["base"]},
        {"id": "top", "dependencies": ["middle"]},
        {"id": "other", "dependencies": []},
    ]
}


def _task(name: str, component: str, *requires: str) -> dict:
    return {
        "id": name,
        "components": [component],
        "writes": [f"output/{name}"],
        "depends_on": list(requires),
    }


def test_same_component_serializes_distinct_writes() -> None:
    tasks = [_task("a", "base"), _task("b", "base")]
    assert plan(COMPONENTS, {"tasks": tasks})["groups"] == [["a"], ["b"]]


def test_transitive_dependency_serializes_distinct_writes() -> None:
    tasks = [_task("a", "base"), _task("b", "top")]
    assert plan(COMPONENTS, {"tasks": tasks})["groups"] == [["a"], ["b"]]


def test_independent_component_waits_for_both_prerequisites() -> None:
    tasks = [
        _task("first", "base"),
        _task("second", "middle", "first"),
        _task("join", "other", "first", "second"),
    ]
    result = plan(COMPONENTS, {"tasks": tasks})
    assert result["groups"] == [["first"], ["second"], ["join"]]


def test_absent_prerequisite_holds_task() -> None:
    result = plan(COMPONENTS, {"tasks": [_task("a", "base", "missing")]})
    assert result["groups"] == []
    assert result["held"] == [{"task": "a", "reason": "unknown-prerequisite"}]


def test_duplicate_task_id_rejected() -> None:
    tasks = [_task("a", "base"), _task("a", "other")]
    with pytest.raises(ValueError):
        plan(COMPONENTS, {"tasks": tasks})


def test_empty_writes_rejected() -> None:
    task = _task("a", "base")
    task["writes"] = []
    with pytest.raises(ValueError):
        plan(COMPONENTS, {"tasks": [task]})


def test_task_count_limit() -> None:
    tasks = [_task(f"task{i:03}", "base") for i in range(256)]
    result = plan(COMPONENTS, {"tasks": tasks})
    assert result["groups"] == [[task["id"]] for task in tasks]
    with pytest.raises(ValueError):
        plan(COMPONENTS, {"tasks": tasks + [_task("extra", "base")]})


def _cli(*paths: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "constrain.work_groups", *paths],
        cwd=Path(__file__).resolve().parents[1] / "src",
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("count", [0, 1, 3])
def test_cli_wrong_argument_count(tmp_path: Path, count: int) -> None:
    result = _cli(*([tmp_path / "unused"] * count))
    assert result.returncode == 64
    assert result.stdout == b""


def test_cli_document_limit_applies_to_each_input(tmp_path: Path) -> None:
    components = tmp_path / "components.json"
    proposed = tmp_path / "tasks.json"
    work = {"tasks": [_task("a", "base")]}
    for path, document in [(components, COMPONENTS), (proposed, work)]:
        path.write_bytes(json.dumps(document).encode().ljust(256 * 1024))

    result = _cli(components, proposed)
    assert result.returncode == 0
    assert result.stdout.endswith(b"\n")
    assert json.loads(result.stdout) == plan(COMPONENTS, work)

    for path in (components, proposed):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        result = _cli(components, proposed)
        assert result.returncode == 65
        assert result.stdout == b""
        path.write_bytes(original)
