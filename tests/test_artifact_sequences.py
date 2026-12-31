"""Every published tile-cache revision must agree across all five artifacts."""

from contextlib import contextmanager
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


@contextmanager
def _record(errors: list[str], label: str):
    try:
        yield
    except (Exception, pytest.fail.Exception) as error:
        errors.append(f"{label}: {type(error).__name__}: {error}")


def _check_disk(out: Path, allowed: tuple[str, ...], errors: list[str]) -> str:
    with _record(errors, "directory"):
        assert {p.name for p in out.iterdir()} == set(FILES)

    owner = allowed[0]
    with _record(errors, "prompt.md"):
        prompt = (out / FILES[0]).read_text(encoding="utf-8")
        owner = prompt.split()[-1]
        assert owner in allowed
        assert prompt == _revision(owner).prompt_md

    references = {"prompt.md": owner}
    fields = (
        lambda doc: doc["constraints"][0]["affected_components"][0],
        lambda doc: doc["authority_map"][0]["component"],
        lambda doc: doc["components"][0]["name"],
        lambda doc: doc["storage_backends"][0]["owner_component"],
    )
    for name, original, reference in zip(FILES[1:], tuple(_revision(owner))[1:], fields, strict=True):
        with _record(errors, name):
            actual = yaml.safe_load((out / name).read_text(encoding="utf-8"))
            assert isinstance(actual, dict), actual
            references[name] = reference(actual)
            assert actual == yaml.safe_load(original)
    with _record(errors, "references"):
        assert len(references) == len(FILES) and set(references.values()) == {owner}, references
    return owner


def _perform(out: Path, current: str, action: str, results: list[list[Path]]) -> tuple[str, ...]:
    def publish(revision: SynthesisArtifacts, overwrite: bool = True) -> None:
        results.append(write_artifacts(output_dir=out, overwrite=overwrite, **asdict(revision)))

    target = "tile-b" if current == "tile-a" else "tile-a"
    candidate = _revision(target)
    allowed = (current,)
    if action in ("initial", "restore"):
        publish(_revision(current), overwrite=action == "restore")
    elif action == "replace":
        assert validate_artifacts(candidate) == []
        publish(candidate)
        allowed = (target,)
    elif action == "collision":
        with pytest.raises(FileExistsError):
            publish(candidate, overwrite=False)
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
            publish(partial)
        except ValueError:
            pass
        else:
            allowed = (target,)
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
                publish(_revision("tile-c"))
            return original(path, content, *args, **kwargs)

        with patch.object(Path, "write_text", write):
            if action == "interrupt":
                with pytest.raises(OSError, match="injected write failure"):
                    publish(candidate)
            else:
                publish(candidate)
                allowed = ("tile-c", target)
        assert triggered
    else:
        raise AssertionError(action)
    return allowed


def _step(out: Path, current: str, action: str) -> str:
    errors = []
    results = []
    allowed = (current,)
    with _record(errors, action):
        allowed = _perform(out, current, action, results)
    # Inspect each return (including the nested writer) even if the action failed.
    for index, paths in enumerate(results, 1):
        with _record(errors, f"write {index} paths"):
            assert sorted(paths) == sorted(out / name for name in FILES)
    published = _check_disk(out, allowed, errors)
    if errors:
        raise AssertionError("\n".join(errors))
    return published


@pytest.mark.parametrize("action", REGRESSIONS)
def test_minimal_replacement(tmp_path: Path, action: str) -> None:
    _step(tmp_path, "tile-a", "initial")
    _step(tmp_path, "tile-a", action)


@pytest.mark.parametrize("action", (*REGRESSIONS, "replace"))
def test_retry_after_regeneration(tmp_path: Path, action: str) -> None:
    _step(tmp_path, "tile-a", "initial")
    owner = _step(tmp_path, "tile-a", action)
    expected = "tile-b" if owner == "tile-a" else "tile-a"
    assert _step(tmp_path, owner, "replace") == expected


def test_failed_publication_restores_previous_revision(tmp_path: Path) -> None:
    _step(tmp_path, "tile-a", "initial")
    original = Path.replace

    def fail_component_map(path, target):
        if target == tmp_path / "component_map.yaml":
            raise OSError("injected replacement failure")
        return original(path, target)

    with patch.object(Path, "replace", fail_component_map):
        with pytest.raises(OSError, match="injected replacement failure"):
            write_artifacts(output_dir=tmp_path, overwrite=True, **asdict(_revision("tile-b")))
    errors = []
    _check_disk(tmp_path, ("tile-a",), errors)
    assert not errors


@pytest.mark.parametrize("seed", range(10))
def test_regeneration_sequence(tmp_path: Path, seed: int) -> None:
    actions = Random(seed).choices(
        ("replace", "collision", "invalid", *REGRESSIONS),
        weights=(8, 3, 2, 2, 2, 2, 2, 2),
        k=50,
    )
    current = "tile-a"
    failures = []
    with _record(failures, "initial"):
        _step(tmp_path, current, "initial")
    for index, action in enumerate(actions, 1):
        before = len(failures)
        with _record(failures, f"step {index} ({action})"):
            current = _step(tmp_path, current, action)
        if len(failures) > before:
            # All observations are recorded before restoring the last good revision.
            with _record(failures, f"restore after step {index}"):
                _step(tmp_path, current, "restore")
    if failures:
        pytest.fail(f"seed={seed} trace={actions}\n" + "\n".join(failures))
