"""Check the published session declarations against the adjacent JSON contract."""

import ast
import json
import re
from pathlib import Path

CONTRACT_DIR = Path(__file__).resolve().parents[2] / "contracts" / "src_constrain_session"
CONTRACT = json.loads((CONTRACT_DIR / "interface.json").read_text(encoding="utf-8"))
MODULE = ast.parse((CONTRACT_DIR / "interface.py").read_text(encoding="utf-8"))
CLASSES = [node for node in MODULE.body if isinstance(node, ast.ClassDef)]
FUNCTIONS = [node for node in MODULE.body if isinstance(node, ast.FunctionDef)]
TYPES = {item["name"]: item for item in CONTRACT["types"]}
SPECS = {item["name"]: item for item in CONTRACT["functions"]}


def test_declarations() -> None:
    assert sorted(cls.name for cls in CLASSES) == sorted(TYPES)
    assert sorted(func.name for func in FUNCTIONS) == sorted(SPECS)


def test_parameters_and_defaults() -> None:
    for func in FUNCTIONS:
        expected = []
        for param in SPECS[func.name]["inputs"]:
            declaration = f"{param['name']}: {param['type_ref']}"
            if not param["required"]:
                declaration += f"={param['default']}"
            expected.append(declaration)
        assert ast.unparse(func.args) == ", ".join(expected), func.name


def test_return_annotations() -> None:
    for func in FUNCTIONS:
        assert func.returns is not None, func.name
        assert ast.unparse(func.returns) == SPECS[func.name]["output_type"], func.name


def test_field_annotations() -> None:
    for cls in CLASSES:
        fields = [
            (node.target.id, ast.unparse(node.annotation))
            for node in cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        expected = [(field["name"], field["type_ref"]) for field in TYPES[cls.name]["fields"]]
        assert sorted(fields) == sorted(expected), cls.name


def test_documented_exceptions() -> None:
    for func in FUNCTIONS:
        doc = ast.get_docstring(func) or ""
        errors = doc.partition("Errors:")[2].split("\n\n", 1)[0]
        documented = re.findall(r"^\s*- (.+?) \((\w+)\):", errors, re.MULTILINE)
        expected = [
            (case["name"], case["error_type"]) for case in SPECS[func.name]["error_cases"]
        ]
        assert sorted(documented) == sorted(expected), func.name
