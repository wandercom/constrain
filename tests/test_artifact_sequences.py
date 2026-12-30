"""Every published tile-cache revision must agree across all five artifacts."""

from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
import yaml

from constrain.synthesizer import (
    SynthesisArtifacts,
    validate_artifacts,
    validate_yaml_content,
    write_artifacts,
)

FILES = (
    "prompt.md", "constraints.yaml", "trust_policy.yaml",
    "component_map.yaml", "schema_hints.yaml",
)
REGRESSIONS = ("comment", "empty", "interrupt", "interleave", "incomplete")


def _revision(owner: str) -> SynthesisArtifacts:
    return SynthesisArtifacts(
        f"# Tile cache owned by {owner}",
        f"constraints:\n  - boundary: tile-cache\n    affected_components: [{owner}]",
        f"authority_map:\n  - component: {owner}\n    domains: [tile-cache]",
        f"components:\n  - name: {owner}\n    authority:\n      domains: [tile-cache]",
        f"storage_backends:\n  - owner_component: {owner}\n    type: redis",
    )


def _write(out: Path, revision: SynthesisArtifacts, overwrite: bool = True) -> None:
    paths = write_artifacts(output_dir=out, overwrite=overwrite, **asdict(revision))
    assert sorted(paths) == sorted(out / name for name in FILES)


def _check_disk(out: Path, allowed: tuple[str, ...]) -> str:
    assert {p.name for p in out.iterdir()} == set(FILES)
    prompt, *documents = [(out / name).read_text(encoding="utf-8") for name in FILES]
    constraints, trust, components, schema = map(yaml.safe_load, documents)
    owner = prompt.split()[-1]
    references = {
        "prompt": owner,
        "constraints": constraints["constraints"][0]["affected_components"][0],
        "trust": trust["authority_map"][0]["component"],
        "components": components["components"][0]["name"],
        "schema": schema["storage_backends"][0]["owner_component"],
    }
    assert set(references.values()) == {owner}, references
    assert owner in allowed
    expected = _revision(owner)
    assert prompt == expected.prompt_md
    for actual, original in zip(documents, tuple(expected)[1:], strict=True):
        assert yaml.safe_load(actual) == yaml.safe_load(original)
    return owner


def _step(out: Path, current: str, action: str) -> str:
    target = "tile-b" if current == "tile-a" else "tile-a"
    candidate = _revision(target)
    allowed = (current,)
    if action == "replace":
        assert validate_artifacts(candidate) == []
        _write(out, candidate)
        allowed = (target,)
    elif action == "collision":
        with pytest.raises(FileExistsError):
            _write(out, candidate, overwrite=False)
    elif action == "invalid":
        with pytest.raises(ValueError, match="constraints.yaml"):
            validate_artifacts(replace(candidate, constraints_yaml="constraints: ["))
    elif action == "comment":
        commented = candidate.component_map_yaml.replace(target, target + " # cache: primary")
        assert validate_yaml_content(commented, "component_map.yaml") == yaml.safe_load(commented)
        assert validate_artifacts(replace(candidate, component_map_yaml=commented)) == []
    elif action == "empty":
        warnings = validate_artifacts(replace(
            candidate,
            component_map_yaml="components: []",
            trust_policy_yaml=candidate.trust_policy_yaml + "\n  - component: tile-index",
        ))
        for name in (target, "tile-index"):
            assert any("authority_map" in warning and name in warning for warning in warnings), name
    elif action == "incomplete":
        # Reject the request or publish a complete, coherent replacement.
        try:
            partial = replace(candidate, schema_hints_yaml="")
            paths = write_artifacts(output_dir=out, overwrite=True, **asdict(partial))
        except ValueError:
            pass
        else:
            published = _check_disk(out, (target,))
            assert sorted(paths) == sorted(out / name for name in FILES)
            return published
    elif action in ("interrupt", "interleave"):
        original = Path.write_text
        triggered = False

        def write(path, content, *args, **kwargs):
            nonlocal triggered
            if not triggered and path.name == "component_map.yaml":
                triggered = True
                if action == "interrupt":
                    raise OSError("injected write failure")
                # Finish a second revision before the first writer resumes.
                _write(out, _revision("tile-c"))
            return original(path, content, *args, **kwargs)

        with patch.object(Path, "write_text", write):
            if action == "interrupt":
                with pytest.raises(OSError, match="injected write failure"):
                    _write(out, candidate)
            else:
                _write(out, candidate)
                allowed = ("tile-c", target)
        assert triggered
    else:
        raise AssertionError(action)
    return _check_disk(out, allowed)


@pytest.mark.parametrize("action", REGRESSIONS)
def test_minimal_replacement(tmp_path: Path, action: str) -> None:
    _write(tmp_path, _revision("tile-a"), overwrite=False)
    _check_disk(tmp_path, ("tile-a",))
    _step(tmp_path, "tile-a", action)


@pytest.mark.parametrize("seed", range(10))
def test_regeneration_sequence(tmp_path: Path, seed: int) -> None:
    actions = Random(seed).choices(
        ("replace", "collision", "invalid", *REGRESSIONS),
        weights=(8, 3, 2, 2, 2, 2, 2, 2),
        k=50,
    )
    current = "tile-a"
    _write(tmp_path, _revision(current), overwrite=False)
    _check_disk(tmp_path, (current,))
    failures = []
    for index, action in enumerate(actions, 1):
        try:
            current = _step(tmp_path, current, action)
        except AssertionError as error:
            failures.append(f"step {index} ({action}): {error}")
            if action in ("comment", "empty", "collision", "invalid"):
                _check_disk(tmp_path, (current,))
            # Restore the last known good revision so one failure cannot mask later ones.
            _write(tmp_path, _revision(current))
            _check_disk(tmp_path, (current,))
    if failures:
        pytest.fail(f"seed={seed} trace={actions}\n" + "\n".join(failures))
