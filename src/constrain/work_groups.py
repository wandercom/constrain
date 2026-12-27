"""Advisory groups from declared component topology and proposed task metadata."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml


class _UniqueMappingLoader(yaml.SafeLoader):
    """Reject ambiguous mapping declarations before interpreting the plan."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError("duplicate mapping key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", value) is not None
    )


def _ids(value: Any, *, nonempty: bool = False) -> set[str]:
    if not isinstance(value, list) or len(value) > 256 or (nonempty and not value):
        raise ValueError("invalid declaration list")
    if not all(_id(x) for x in value) or len(set(value)) != len(value):
        raise ValueError("invalid declaration identity")
    return set(value)


def plan(component_map: Any, proposed: Any) -> dict[str, Any]:
    if not isinstance(component_map, dict) or not isinstance(
        component_map.get("components"), list
    ):
        raise TypeError("component map unavailable")
    components = component_map["components"]
    if not components or len(components) > 256:
        raise ValueError("invalid component map size")
    dependencies = {}
    for row in components:
        if (
            not isinstance(row, dict)
            or not _id(row.get("id"))
            or row["id"] in dependencies
        ):
            raise ValueError("invalid component identity")
        dependencies[row["id"]] = _ids(row.get("dependencies"))
    known = set(dependencies)
    if any(deps - known for deps in dependencies.values()):
        raise ValueError("unknown component dependency")
    closure = {}
    for component in known:
        seen = set()
        pending = list(dependencies[component])
        while pending:
            dep = pending.pop()
            if dep not in seen:
                seen.add(dep)
                pending.extend(dependencies[dep] - seen)
        closure[component] = seen
    if not isinstance(proposed, dict) or set(proposed) != {"tasks"}:
        raise ValueError("invalid proposed work")
    rows = proposed["tasks"]
    if not isinstance(rows, list) or len(rows) > 256:
        raise ValueError("invalid task count")
    tasks = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "id",
            "components",
            "writes",
            "depends_on",
        }:
            raise ValueError("incomplete task declaration")
        if not _id(row["id"]) or row["id"] in tasks:
            raise ValueError("invalid task identity")
        tasks[row["id"]] = (
            _ids(row["components"], nonempty=True),
            _ids(row["writes"], nonempty=True),
            _ids(row["depends_on"]),
        )
    held = {}
    for key, (scope, _, prerequisites) in tasks.items():
        if scope - known:
            held[key] = "unknown-component"
        elif prerequisites - tasks.keys():
            held[key] = "unknown-prerequisite"

    def conflict(a: str, b: str) -> bool:
        ac, aw, _ = tasks[a]
        bc, bw, _ = tasks[b]
        return bool(
            ac & bc
            or aw & bw
            or any(
                other in closure[c] or c in closure[other] for c in ac for other in bc
            )
        )

    groups = []
    planned = set()
    pending = set(tasks) - held.keys()
    while pending:
        ready = sorted(key for key in pending if tasks[key][2] <= planned)
        if not ready:
            for key in sorted(pending):
                held[key] = "unresolved-prerequisite"
            break
        group = []
        for key in ready:
            if not any(conflict(key, other) for other in group):
                group.append(key)
        groups.append(group)
        planned.update(group)
        pending.difference_update(group)
    return {
        "schema": "constrain-work-groups/1",
        "advisory_only": True,
        "coverage": "declared-component-dependencies-and-write-resource-identities",
        "groups": groups,
        "held": [{"task": key, "reason": held[key]} for key in sorted(held)],
        "execution_authorized": False,
    }


def main() -> int:
    if len(sys.argv) != 3:
        return 64
    try:
        paths = [Path(name) for name in sys.argv[1:]]
        values = []
        for path in paths:
            with path.open("rb") as stream:
                data = stream.read(256 * 1024 + 1)
                if len(data) > 256 * 1024:
                    raise ValueError("document too large")
                values.append(yaml.load(data, Loader=_UniqueMappingLoader))
        print(json.dumps(plan(*values), sort_keys=True))
    except (OSError, ValueError, yaml.YAMLError, TypeError):
        print("constrain work-groups: declarations unavailable", file=sys.stderr)
        return 65
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
