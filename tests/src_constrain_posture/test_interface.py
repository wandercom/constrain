"""Check the posture declarations against their JSON contract without importing the stub."""

import ast
import json
from pathlib import Path

import pytest


CONTRACT_DIR = Path(__file__).resolve().parents[2] / "contracts" / "src_constrain_posture"
CONTRACT = json.loads((CONTRACT_DIR / "interface.json").read_text(encoding="utf-8"))
INTERFACE = ast.parse((CONTRACT_DIR / "interface.py").read_text(encoding="utf-8"))
ENUMS = {node.name: node for node in INTERFACE.body if isinstance(node, ast.ClassDef)}
FUNCTIONS = {node.name: node for node in INTERFACE.body if isinstance(node, ast.FunctionDef)}
SPECS = {spec["name"]: spec for spec in CONTRACT["functions"]}


def test_enum_members() -> None:
    for spec in CONTRACT["types"]:
        enum = ENUMS[spec["name"]]
        assert [ast.unparse(base) for base in enum.bases] == ["Enum"]
        members = [
            (ast.unparse(target), ast.literal_eval(statement.value))
            for statement in enum.body
            if isinstance(statement, ast.Assign)
            for target in statement.targets
        ]
        assert members == [(value, value) for value in spec["variants"]], enum.name


def test_function_signatures() -> None:
    for name, spec in SPECS.items():
        assert name in FUNCTIONS
        function = FUNCTIONS[name]
        parameters = []
        for argument in spec["inputs"]:
            parameter = f"{argument['name']}: {argument['type_ref']}"
            if not argument["required"]:
                parameter += f"={argument['default'] or 'None'}"
            parameters.append(parameter)
        assert ast.unparse(function.args) == ", ".join(parameters), name
        assert function.returns is not None
        assert ast.unparse(function.returns) == spec["output_type"], name


def _postconditions(name: str) -> list[str]:
    doc = ast.get_docstring(FUNCTIONS[name]) or ""
    section = doc.partition("Postconditions:")[2].strip().split("\n\n", 1)[0]
    return [line.strip().removeprefix("- ") for line in section.splitlines()]


@pytest.mark.parametrize("name", ["_synthesize_prompt", "_revision_prompt"])
def test_prompt_output(name: str) -> None:
    assert _postconditions(name) == SPECS[name]["postconditions"]


def test_error_cases() -> None:
    for name, spec in SPECS.items():
        for case in spec["error_cases"]:
            doc = ast.get_docstring(FUNCTIONS[name]) or ""
            expected = f"{case['name']} ({case['error_type']}): {case['condition']}"
            if "message" in case["error_data"]:
                expected += f" message: {case['error_data']['message']}"
            assert expected in " ".join(doc.split()), name


def test_posture_priority() -> None:
    spec = SPECS["select_posture"]
    doc = ast.get_docstring(FUNCTIONS["select_posture"]) or ""
    assert spec["description"] in doc
    assert _postconditions("select_posture") == spec["postconditions"]
