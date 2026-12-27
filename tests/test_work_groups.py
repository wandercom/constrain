import json
import os
import subprocess
import sys
from pathlib import Path

from constrain.work_groups import plan

MAP = {
    "components": [
        {"id": "a", "dependencies": []},
        {"id": "b", "dependencies": ["a"]},
        {"id": "c", "dependencies": []},
    ]
}


def task(name, component, writes, depends=()):
    return {
        "id": name,
        "components": [component],
        "writes": writes,
        "depends_on": list(depends),
    }


def test_parallel_declared_groups_and_prerequisites():
    proposed = {
        "tasks": [
            task("a", "a", ["a"]),
            task("b", "b", ["b"]),
            task("c", "c", ["c"]),
            task("after", "c", ["shared"], ["a"]),
            task("missing", "unknown", ["x"]),
            task("cycle", "a", ["y"], ["cycle"]),
            task("blocked", "c", ["z"], ["missing"]),
        ]
    }
    got = plan(MAP, proposed)
    assert got["groups"] == [["a", "c"], ["after", "b"]]
    assert got["held"] == [
        {"task": "blocked", "reason": "unresolved-prerequisite"},
        {"task": "cycle", "reason": "unresolved-prerequisite"},
        {"task": "missing", "reason": "unknown-component"},
    ]
    assert got["execution_authorized"] is False


def test_actual_cli_shared_writes_serialize(tmp_path):
    component_map = tmp_path / "components.json"
    proposed = tmp_path / "proposed.json"
    component_map.write_text(json.dumps(MAP))
    proposed.write_text(
        json.dumps({"tasks": [task("a", "a", ["shared"]), task("c", "c", ["shared"])]})
    )
    src = Path(__file__).parents[1] / "src"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "constrain.work_groups",
            str(component_map),
            str(proposed),
        ],
        env={**os.environ, "PYTHONPATH": str(src)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["groups"] == [["a"], ["c"]]


def test_cli_duplicate_yaml_mapping_keys_refuse(tmp_path):
    component_map = tmp_path / "components.yaml"
    proposed = tmp_path / "proposed.yaml"
    component_map.write_text("components:\n- id: a\n  dependencies: []\n")
    src = Path(__file__).parents[1] / "src"
    variants = [
        "tasks: []\ntasks: []\n",
        "tasks:\n- id: x\n  components: [a]\n  writes: [first]\n  writes: [second]\n  depends_on: []\n",
    ]
    for value in variants:
        proposed.write_text(value)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "constrain.work_groups",
                str(component_map),
                str(proposed),
            ],
            env={**os.environ, "PYTHONPATH": str(src)},
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 65
        assert result.stdout == ""
        assert "first" not in result.stderr and "second" not in result.stderr
