"""Regroup edited declarations without losing prerequisites or held tasks."""

import json
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from random import Random

import pytest

from constrain.work_groups import plan

from .test_work_groups import task
from .test_work_groups_boundaries import _cli

GRAPH: dict[str, list[str]] = {"x": [], "y": [], "z": ["w"], "w": ["x"]}
PROPOSAL = """\
tasks:
- {id: a, components: [x], writes: [p], depends_on: []}
- id: b
  components: [y]
  writes: [q]
"""


def _component_map(graph: dict[str, list[str]]) -> dict:
    return {
        "components": [
            {"id": key, "dependencies": deps} for key, deps in graph.items()
        ]
    }


@pytest.fixture
def declarations(tmp_path: Path) -> tuple[Path, Path]:
    components = tmp_path / "components.yaml"
    proposed = tmp_path / "tasks.yaml"
    components.write_text(json.dumps(_component_map(GRAPH)))
    return components, proposed


def test_cli_duplicate_prerequisite_fields(declarations: tuple[Path, Path]) -> None:
    components, proposed = declarations
    proposed.write_text(PROPOSAL + "  depends_on: [a]\n  depends_on: []\n")
    refused = _cli(components, proposed)
    assert refused.returncode == 65
    assert refused.stdout == b""


@pytest.mark.parametrize("field", ["depends_on: [a]", "<<: {depends_on: [a]}"])
def test_cli_single_prerequisite(declarations: tuple[Path, Path], field: str) -> None:
    components, proposed = declarations
    proposed.write_text(PROPOSAL + f"  {field}\n")
    result = _cli(components, proposed)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["groups"] == [["a"], ["b"]]


def _edit(rng: Random, graph: dict[str, list[str]], tasks: dict[str, dict]) -> str:
    action = rng.choices(
        [
            "add", "remove", "clear", "cycle", "put",
            "withdraw", "scope", "writes", "topology",
        ],
        weights=[17, 10, 8, 7, 9, 6, 8, 8, 7],
    )[0]
    ids = list(tasks)
    if not ids or action == "put":
        key = rng.choice("abcdef")
        tasks[key] = task(key, rng.choice(list(graph)), [rng.choice("pqrs")])
        return "put"

    key = rng.choice(ids)
    row = tasks[key]
    deps = row["depends_on"]
    if action == "add":
        other = rng.choice(ids + ["missing"])
        if other not in deps:
            deps.append(other)
    elif action == "remove" and deps:
        deps.remove(rng.choice(deps))
    elif action == "clear":
        deps.clear()
    elif action == "cycle":
        other = rng.choice(ids)
        row["depends_on"] = [other]
        tasks[other]["depends_on"] = [key]
    elif action == "withdraw":
        del tasks[key]
    elif action == "scope":
        row["components"] = rng.sample([*graph, "unknown"], rng.randint(1, 2))
    elif action == "writes":
        row["writes"] = rng.sample("pqrs", rng.randint(1, 2))
    elif action == "topology":
        graph[rng.choice(list(graph))] = rng.sample(list(graph), rng.randint(0, 2))
    return action


def _check(graph: dict[str, list[str]], tasks: dict[str, dict], report: dict) -> None:
    assert report["advisory_only"] is True
    assert report["execution_authorized"] is False
    groups = report["groups"]
    held = {row["task"]: row["reason"] for row in report["held"]}
    assert all(groups)
    counts = Counter(key for group in groups for key in group)
    counts.update(row["task"] for row in report["held"])
    assert counts == Counter(tasks.keys())
    position = {key: i for i, group in enumerate(groups) for key in group}

    # Walk each task's ancestry independently of the proposed group order.
    def feasible(key: str, ancestors: set[str]) -> bool:
        if key in ancestors or key not in tasks:
            return False
        row = tasks[key]
        return set(row["components"]) <= graph.keys() and all(
            feasible(dep, ancestors | {key}) for dep in row["depends_on"]
        )

    for key, row in tasks.items():
        assert (key in position) == feasible(key, set())
        if key in position:
            for dep in row["depends_on"]:
                assert dep in position and position[dep] < position[key]
        elif set(row["components"]) - graph.keys():
            assert held[key] == "unknown-component"
        elif set(row["depends_on"]) - tasks.keys():
            assert held[key] == "unknown-prerequisite"
        else:
            assert held[key] == "unresolved-prerequisite"

    def expanded(key: str) -> set[str]:
        scope = set(tasks[key]["components"])
        for _ in graph:
            scope |= {dep for component in scope for dep in graph[component]}
        return scope

    for group in groups:
        for a, b in combinations(group, 2):
            assert expanded(a).isdisjoint(tasks[b]["components"])
            assert expanded(b).isdisjoint(tasks[a]["components"])
            assert set(tasks[a]["writes"]).isdisjoint(tasks[b]["writes"])


# Seed 92 gives two ready tasks with overlapping but unequal component sets.
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 7, 8, 9, 92])
def test_regroup_after_edits(seed: int) -> None:
    rng = Random(seed)
    graph = deepcopy(GRAPH)
    tasks = {"a": task("a", "x", ["p"]), "b": task("b", "y", ["q"], ["a"])}
    for step in range(1, 51):
        action = _edit(rng, graph, tasks)
        inputs = _component_map(graph), {"tasks": list(tasks.values())}
        snapshot = deepcopy(inputs)
        report = plan(*snapshot)
        try:
            assert snapshot == inputs
            _check(graph, tasks, report)
        except AssertionError as exc:
            exc.add_note(f"seed={seed} step={step} action={action} inputs={inputs}")
            raise
