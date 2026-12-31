"""Parse synthesis output and publish each artifact only after writing it in full."""

from __future__ import annotations

import ctypes
import errno
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from threading import Lock

import yaml


@dataclass
class SynthesisArtifacts:
    """All artifacts produced during synthesis.

    Supports iteration/unpacking for backward compatibility:
        prompt_md, constraints_yaml = parse_synthesis_output(raw)
    """

    prompt_md: str
    constraints_yaml: str
    trust_policy_yaml: str = ""
    component_map_yaml: str = ""
    schema_hints_yaml: str = ""

    def __iter__(self):
        yield self.prompt_md
        yield self.constraints_yaml
        yield self.trust_policy_yaml
        yield self.component_map_yaml
        yield self.schema_hints_yaml

    def __getitem__(self, index):
        return (
            self.prompt_md,
            self.constraints_yaml,
            self.trust_policy_yaml,
            self.component_map_yaml,
            self.schema_hints_yaml,
        )[index]

    def __len__(self):
        return 5


# Ordered delimiters — must appear in this order in the LLM output
_DELIMITERS = [
    "--- PROMPT ---",
    "--- CONSTRAINTS ---",
    "--- TRUST_POLICY ---",
    "--- COMPONENT_MAP ---",
    "--- SCHEMA_HINTS ---",
]


def parse_synthesis_output(raw: str) -> SynthesisArtifacts:
    """Parse delimited LLM output into four artifacts.

    Returns a SynthesisArtifacts with prompt_md, constraints_yaml,
    trust_policy_yaml, and component_map_yaml.

    For backward compatibility, also works when called expecting a 2-tuple:
    the returned SynthesisArtifacts can be iterated to get (prompt_md, constraints_yaml).
    """
    positions = []
    for delim in _DELIMITERS:
        idx = raw.find(delim)
        if idx == -1:
            # PROMPT and CONSTRAINTS are required; others are optional
            if delim in (_DELIMITERS[0], _DELIMITERS[1]):
                raise ValueError(
                    f"Synthesis output missing required delimiter '{delim}'."
                )
            positions.append(-1)
        else:
            positions.append(idx)

    def _extract(start_idx: int, delim: str, next_positions: list[int]) -> str:
        if start_idx == -1:
            return ""
        content_start = start_idx + len(delim)
        # Find the next delimiter that exists
        end = len(raw)
        for np in next_positions:
            if np != -1:
                end = np
                break
        return raw[content_start:end].strip()

    prompt_md = _extract(
        positions[0], _DELIMITERS[0], [positions[1], positions[2], positions[3], positions[4]]
    )
    # Repeated headings alone don't satisfy the required prompt.
    if not prompt_md.replace(_DELIMITERS[0], "").strip():
        prompt_md = ""
    constraints_yaml = _extract(
        positions[1], _DELIMITERS[1], [positions[2], positions[3], positions[4]]
    )
    trust_policy_yaml = _extract(
        positions[2], _DELIMITERS[2], [positions[3], positions[4]]
    )
    component_map_yaml = _extract(
        positions[3], _DELIMITERS[3], [positions[4]]
    )
    schema_hints_yaml = _extract(
        positions[4], _DELIMITERS[4], []
    )

    return SynthesisArtifacts(
        prompt_md=prompt_md,
        constraints_yaml=constraints_yaml,
        trust_policy_yaml=trust_policy_yaml,
        component_map_yaml=component_map_yaml,
        schema_hints_yaml=schema_hints_yaml,
    )


def render_pact_criteria(prompt_md: str, interview: list[str]) -> str:
    """Use the accepted briefing's criteria, which a revision can replace."""
    # Locate headings outside fenced examples. Slice the Markdown itself so
    # line breaks and literal characters in a criterion survive unchanged.
    start = end = None
    fence = ""
    for match in re.finditer(
        r"(?:^|[\r\n]) {0,3}(`{3,}|~{3,}|#{1,6}(?=[ \t\r\n]|$))([^\r\n]*)", prompt_md
    ):
        marker, text = match.groups()
        if fence:
            if marker.startswith(fence) and not text.strip():
                fence = ""
        elif marker.startswith("#"):
            title = " ".join(text.rstrip(" \t:#").lower().split())
            if title in ("done when", "acceptance criteria"):
                start, end = match.end(), None
            elif start is not None and end is None:
                end = match.start()
        elif marker.startswith("~") or "`" not in text:
            fence = marker

    # Synthesis strips trailing whitespace from the whole briefing. Keep the
    # original strings if it ended with an unchanged copy of the interview list.
    original = "\n".join(f"- {item}" for item in interview)
    if start is None or prompt_md[start:].strip() == original.rstrip():
        return original
    section = prompt_md[start:end].strip("\r\n")
    return section if section.strip() else ""


def sanitize_yaml(content: str) -> str:
    """Fix common LLM YAML generation mistakes before parsing.

    Handles:
    - Markdown code fences wrapping YAML content
    - Unquoted string values containing colons (the most common LLM error)
    """
    # Strip markdown code fences
    content = re.sub(r'^```(?:yaml)?\s*\n', '', content, flags=re.MULTILINE)
    content = re.sub(r'^```\s*$', '', content, flags=re.MULTILINE)

    lines = content.splitlines(keepends=True)
    fixed = lines.copy()
    for index, line in enumerate(lines):
        body = line.rstrip('\r\n\x85\u2028\u2029')
        stripped = body.lstrip()
        # Skip comments, blank lines, block scalars, list-only lines
        if not stripped or stripped.startswith('#') or stripped in ('|', '>', '|-', '>-'):
            continue

        # Match YAML key-value lines: "  key: value"
        # Only fix lines where the VALUE portion contains an unquoted colon
        m = re.match(r'^(\s*-?\s*)([A-Za-z_][A-Za-z0-9_]*):\s+(.+)$', body)
        if m:
            indent, key, value = m.group(1), m.group(2), m.group(3)
            # Don't touch values that are already quoted, are numbers, booleans,
            # null, lists, or anchors/aliases
            if (value.startswith('"') or value.startswith("'") or value.startswith('#') or
                    value.startswith('[') or value.startswith('{') or
                    value.startswith('&') or value.startswith('*') or
                    re.match(r'^(true|false|null|~|\d+\.?\d*([eE][+-]?\d+)?|0x[0-9a-fA-F]+)$',
                             value, re.IGNORECASE)):
                continue

            # A colon in a trailing comment is not part of the scalar.
            comment = re.search(r'\s+#.*$', value)
            suffix = comment.group() if comment else ""
            value = value.removesuffix(suffix)
            # If the value contains a colon followed by space (or end), it needs quoting
            if re.search(r':\s|:$', value):
                escaped = value.replace('\\', '\\\\').replace('"', '\\"')
                ending = line[len(body):]
                fixed[index] = f'{indent}{key}: "{escaped}"{suffix}{ending}'

    if fixed == lines:
        return content

    # Keep documents the validator already accepts. A syntax check alone
    # would miss unknown tags such as "!Important:". Scalar constructors
    # can also raise Python conversion errors outside the YAML hierarchy.
    try:
        yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, LookupError, AttributeError, OverflowError, RecursionError):
        pass
    else:
        return content

    # Scan after tentative repairs so an earlier unquoted colon cannot hide
    # a literal or folded scalar. Restore its body from the original lines.
    try:
        for token in yaml.scan(''.join(fixed), Loader=yaml.SafeLoader):
            if isinstance(token, yaml.tokens.ScalarToken) and token.style in ('|', '>'):
                start = token.start_mark.line + 1
                end = token.end_mark.line
                if token.end_mark.column:  # Last line has no terminating newline.
                    end += 1
                fixed[start:end] = lines[start:end]
    except yaml.YAMLError:
        pass  # Validation will report any remaining syntax errors.

    return ''.join(fixed)


def validate_yaml_content(content: str, name: str) -> dict | list | None:
    """Parse YAML content and raise ValueError if invalid.

    Sanitizes common LLM formatting errors before parsing.
    Returns the parsed data structure or None if content is empty.
    """
    if not content.strip():
        return None
    content = sanitize_yaml(content)
    try:
        return yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in {name}: {e}")


def validate_artifacts(artifacts: SynthesisArtifacts) -> list[str]:
    """Cross-validate all artifacts for internal consistency.

    Returns a list of warning strings. Raises ValueError for hard errors
    (invalid YAML).
    """
    warnings: list[str] = []

    # Validate YAML documents
    constraints_data = validate_yaml_content(
        artifacts.constraints_yaml, "constraints.yaml"
    )
    trust_data = validate_yaml_content(
        artifacts.trust_policy_yaml, "trust_policy.yaml"
    )
    component_data = validate_yaml_content(
        artifacts.component_map_yaml, "component_map.yaml"
    )
    schema_data = validate_yaml_content(
        artifacts.schema_hints_yaml, "schema_hints.yaml"
    )

    # Extract component names from component_map
    cm_components: set[str] = set()
    if isinstance(component_data, dict):
        for comp in component_data.get("components", []):
            if isinstance(comp, dict) and "name" in comp:
                cm_components.add(comp["name"])

    # Extract component names from trust_policy authority_map
    tp_components: set[str] = set()
    if isinstance(trust_data, dict):
        for entry in trust_data.get("authority_map", []):
            if isinstance(entry, dict) and "component" in entry:
                tp_components.add(entry["component"])

    # Cross-validate: authority_map components must exist in component_map
    if isinstance(component_data, dict) and "components" in component_data:
        orphans = tp_components - cm_components
        if orphans:
            warnings.append(
                f"trust_policy.yaml authority_map references components not in "
                f"component_map.yaml: {sorted(orphans)}"
            )

    # FA-C-013: No two components should claim authority for overlapping domains
    if isinstance(component_data, dict):
        domain_owners: dict[str, str] = {}
        for comp in component_data.get("components", []):
            if not isinstance(comp, dict):
                continue
            name = comp.get("name", "")
            authority = comp.get("authority", {})
            if not isinstance(authority, dict):
                continue
            for domain in authority.get("domains", []):
                if domain in domain_owners:
                    warnings.append(
                        f"Overlapping authority: both '{domain_owners[domain]}' and "
                        f"'{name}' claim domain '{domain}'"
                    )
                else:
                    domain_owners[domain] = name

    # FA-C-015: edges consistent with dependencies
    if isinstance(component_data, dict):
        edges_set: set[tuple[str, str]] = set()
        for edge in component_data.get("edges", []):
            if isinstance(edge, dict):
                edges_set.add((edge.get("from", ""), edge.get("to", "")))
        for comp in component_data.get("components", []):
            if not isinstance(comp, dict):
                continue
            name = comp.get("name", "")
            for dep in comp.get("dependencies", []):
                if (name, dep) not in edges_set:
                    warnings.append(
                        f"Component '{name}' depends on '{dep}' but no edge "
                        f"from '{name}' to '{dep}' exists"
                    )

    # FA-C-020: authority_override_floor >= trust.floor
    if isinstance(trust_data, dict):
        trust_cfg = trust_data.get("trust", {})
        if isinstance(trust_cfg, dict):
            floor = trust_cfg.get("floor")
            override_floor = trust_cfg.get("authority_override_floor")
            if (
                floor is not None
                and override_floor is not None
                and override_floor < floor
            ):
                warnings.append(
                    f"trust_policy.yaml: authority_override_floor ({override_floor}) "
                    f"is less than trust.floor ({floor})"
                )

    # FA-C-023: field_hints with sensitive tiers must have at least one annotation
    _SENSITIVE_TIERS = {"PII", "FINANCIAL", "AUTH", "COMPLIANCE"}
    if isinstance(schema_data, dict):
        for hint in schema_data.get("field_hints", []):
            if not isinstance(hint, dict):
                continue
            tier = hint.get("likely_classification")
            annotations = hint.get("likely_annotations", [])
            if tier in _SENSITIVE_TIERS and not annotations:
                warnings.append(
                    f"schema_hints.yaml: field_hint with classification "
                    f"'{tier}' has no likely_annotations "
                    f"(field: {hint.get('field_description', '?')})"
                )

    return warnings


_ALL_ARTIFACT_FILES = [
    "prompt.md",
    "constraints.yaml",
    "trust_policy.yaml",
    "component_map.yaml",
    "schema_hints.yaml",
    "boundary_register.yaml",
]


_OPTIONAL_ARTIFACT_FILES = {
    "trust_policy.yaml",
    "component_map.yaml",
    "schema_hints.yaml",
    "boundary_register.yaml",
}

# Written by code from the typed register; emitted verbatim (never "sanitized",
# which could alter a literal).
_VERBATIM_ARTIFACT_FILES = {"boundary_register.yaml"}


def _links_unsupported(exc: OSError) -> bool:
    return (
        exc.errno in (errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EINVAL)
        or getattr(exc, "winerror", None) in (1, 50)
    )


def _publish_new(staged: Path, path: Path) -> None:
    """Publish without replacing a competing creator, even without hard links."""
    try:
        path.hardlink_to(staged)
        return
    except OSError as exc:
        if not _links_unsupported(exc):
            raise
        if os.name == "nt":
            staged.rename(path)  # Windows rename refuses existing destinations.
            return
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            # renamex_np with RENAME_EXCL
            result = libc.renamex_np(os.fsencode(staged), os.fsencode(path), 4)
        elif sys.platform == "linux" and hasattr(libc, "renameat2"):
            # AT_FDCWD, RENAME_NOREPLACE
            result = libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(path), 1)
        else:
            raise
        if result:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), path) from exc


def _has_acl(path: Path) -> bool:
    """Refuse unknown access controls instead of silently dropping them."""
    if sys.platform == "linux":
        try:
            os.getxattr(path, "system.posix_acl_access", follow_symlinks=False)
        except OSError as exc:
            if exc.errno in (errno.ENODATA, errno.ENOTSUP):
                return False
            raise
        return True
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        libc.acl_get_link_np.restype = ctypes.c_void_p
        acl = libc.acl_get_link_np(os.fsencode(path), 0x100)  # ACL_TYPE_EXTENDED
        if acl:
            libc.acl_free(ctypes.c_void_p(acl))
            return True
        code = ctypes.get_errno()
        if code == errno.ENOENT:  # Darwin also returns ENOENT for no ACL.
            path.lstat()
            return False
        raise OSError(code, os.strerror(code), path)
    return True


def _windows_security(path: Path) -> bytes:
    # Compare self-relative owner, group and discretionary ACL descriptors.
    get_security = ctypes.WinDLL("advapi32", use_last_error=True).GetFileSecurityW
    size = ctypes.c_ulong()
    get_security(str(path), 7, None, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    data = ctypes.create_string_buffer(size.value)
    if not get_security(str(path), 7, data, size.value, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return data.raw


def _prepare_replacement(staged: Path, path: Path, backup: Path) -> None:
    """Check access controls and save the current file for rollback."""
    current = path.lstat()
    if not stat.S_ISREG(current.st_mode):
        raise FileExistsError(f"Cannot replace non-regular artifact: {path}")
    # Directory write access alone can allow replacing a read-only file.
    if not current.st_mode & stat.S_IWUSR:
        raise PermissionError(f"Cannot overwrite read-only artifact: {path}")
    if os.name == "nt":
        safe = _windows_security(path) == _windows_security(staged)
    else:
        new = staged.stat()
        safe = (
            (new.st_uid, new.st_gid) == (current.st_uid, current.st_gid)
            and not _has_acl(path)
            and not _has_acl(staged)
        )
    if not safe:
        raise PermissionError(f"Cannot preserve ownership or ACL for {path}")
    staged.chmod(current.st_mode & 0o777)
    try:
        backup.hardlink_to(path)
    except OSError as exc:
        if not _links_unsupported(exc):
            raise
        copy2(path, backup)


_publish_lock = Lock()


def write_artifacts(
    prompt_md: str,
    constraints_yaml: str,
    output_dir: str | Path,
    overwrite: bool = False,
    trust_policy_yaml: str = "",
    component_map_yaml: str = "",
    schema_hints_yaml: str = "",
    boundary_register_yaml: str = "",
) -> list[Path]:
    """Write all artifacts to output_dir.

    Stage the full set, publish each file atomically, and roll back earlier
    publications if a later file fails. Returns the list of paths written.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = {
        "prompt.md": prompt_md,
        "constraints.yaml": constraints_yaml,
        "trust_policy.yaml": trust_policy_yaml,
        "component_map.yaml": component_map_yaml,
        "schema_hints.yaml": schema_hints_yaml,
        "boundary_register.yaml": boundary_register_yaml,
    }

    # Stage all writes before publication, including any YAML repairs.
    with TemporaryDirectory(dir=out) as directory:
        stage = Path(directory)
        written = []
        for name, content in files.items():
            if not content and name in _OPTIONAL_ARTIFACT_FILES:
                continue
            if name.endswith(".yaml") and name not in _VERBATIM_ARTIFACT_FILES:
                content = sanitize_yaml(content)
            (stage / name).write_text(content, encoding="utf-8")
            written.append(out / name)

        # Recheck after staging because another writer may have finished.
        with _publish_lock:
            existing = []
            for name in files:
                path = out / name
                try:
                    mode = path.lstat().st_mode
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(mode):
                    raise FileExistsError(f"Refusing to publish through symlink: {path}")
                existing.append(path)
            if existing and not overwrite:
                names = ", ".join(p.name for p in existing)
                raise FileExistsError(
                    f"Artifact(s) already exist: {names}. Use overwrite=True to replace."
                )
            for path in existing:
                if path not in written:
                    raise ValueError(f"Incomplete replacement would retain stale {path.name}")

            # Keep the old files available until every replacement succeeds.
            backup = stage / "previous"
            backup.mkdir()
            for path in existing:
                _prepare_replacement(stage / path.name, path, backup / path.name)

            published = []
            try:
                for path in written:
                    staged = stage / path.name
                    if path in existing:
                        staged.replace(path)
                    else:
                        try:
                            _publish_new(staged, path)
                        except FileExistsError:
                            if not overwrite:
                                raise
                            # A competing creator won after the preflight check.
                            _prepare_replacement(staged, path, backup / path.name)
                            existing.append(path)
                            staged.replace(path)
                    published.append(path)
            except BaseException:
                for path in reversed(published):
                    if path in existing:
                        (backup / path.name).replace(path)
                    else:
                        path.unlink()
                raise

    return written
