"""Optional kindex integration — graceful degradation when unavailable.

Provides context enrichment on session start and artifact publishing on
session completion via kindex's knowledge graph. All methods are silent
no-ops when kindex is not installed or inaccessible.

Usage from constrain::

    from constrain.kindex_integration import kindex

    context = kindex.fetch_context("auth service constraints")
    kindex.publish_constraints(yaml_content, tags=["auth"])
    kindex.close()
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

_TOOL_NAME = "constrain"


# ── Availability ──────────────────────────────────────────────

_store = None
_config = None
_checked = False


def is_available() -> bool:
    """Check if kindex is installed and the store is accessible."""
    global _checked
    enabled = os.environ.get("CONSTRAIN_KINDEX", "on").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return False
    if _checked:
        return _store is not None
    _checked = True
    return _init_store()


def _init_store() -> bool:
    global _store, _config
    try:
        from kindex.config import load_config
        from kindex.store import Store

        _config = load_config()
        _store = Store(_config)
        return True
    except Exception as e:
        logger.debug("Kindex not available: %s", e)
        return False


def _cli_available() -> bool:
    return shutil.which("kin") is not None


# ── Context Fetch ──────────────────────────────────────────────


def fetch_context(topic: str, max_tokens: int = 1500) -> str:
    """Search kindex for context related to a topic.

    Returns a formatted markdown context block, or empty string.
    """
    if not is_available():
        return ""
    try:
        from kindex.retrieve import format_context_block, hybrid_search

        results = hybrid_search(_store, topic, top_k=10)
        if not results:
            return ""
        return format_context_block(
            _store, results, query=topic, level="abridged"
        )
    except Exception as e:
        logger.debug("Kindex context fetch failed: %s", e)
        return ""


def search(query: str, top_k: int = 10) -> list[dict]:
    """Search the knowledge graph. Returns list of result dicts."""
    if not is_available():
        return []
    try:
        from kindex.retrieve import hybrid_search

        return hybrid_search(_store, query, top_k=top_k)
    except Exception as e:
        logger.debug("Kindex search failed: %s", e)
        return []


# ── Artifact Publishing ───────────────────────────────────────


def publish_node(
    title: str,
    content: str,
    node_type: str = "concept",
    tags: list[str] | None = None,
    extra: dict | None = None,
) -> str | None:
    """Publish a single node to the graph. Returns node ID or None."""
    if not is_available():
        return None
    try:
        return _store.add_node(
            title=title,
            content=content,
            node_type=node_type,
            domains=tags or [],
            prov_source=_TOOL_NAME,
            prov_activity="artifact-publish",
            extra=extra or {},
        )
    except Exception as e:
        logger.debug("Kindex publish failed: %s", e)
        return None


def _generated_artifact_metadata(filename: str) -> dict[str, str]:
    """Descriptive provenance only; never a human assertion or authority grant."""
    return {"artifact_origin": "constrain-generated", "artifact_file": filename}


def publish_system_briefing(system_description: str, prompt_md: str) -> str | None:
    """Publish a generated briefing reference, not its instructional prose."""
    metadata = _generated_artifact_metadata("prompt.md")
    if prompt_md:
        digest = hashlib.sha256(prompt_md.encode("utf-8")).hexdigest()
        metadata["artifact_sha256"] = digest
        content = f"Constrain-generated system briefing: prompt.md (SHA-256: {digest})."
    else:
        content = "Constrain-generated system description; no briefing content available."
    return publish_node(
        title=f"System: {system_description}",
        content=content,
        node_type="concept",
        tags=["constrain", "system"],
        extra=metadata,
    )


def publish_constraints(
    constraints_yaml: str, tags: list[str] | None = None, *, generated: bool = False
) -> int:
    """Parse constraints.yaml and publish each constraint as a node.

    Returns number of constraints published.
    """
    if not is_available() or not constraints_yaml.strip():
        return 0
    try:
        import yaml

        data = yaml.safe_load(constraints_yaml)
        if not isinstance(data, dict):
            return 0
        count = 0
        for c in data.get("constraints", []):
            if not isinstance(c, dict):
                continue
            cid = c.get("id", "?")
            boundary = c.get("boundary", "")
            condition = c.get("condition", "")
            violation = c.get("violation", "")
            severity = c.get("severity", "")
            rationale = c.get("rationale", "")
            content = (
                f"Boundary: {boundary}\n"
                f"Condition: {condition}\n"
                f"Violation: {violation}\n"
                f"Severity: {severity}\n"
                f"Rationale: {rationale}"
            )
            node_tags = list(tags or [])
            tier = c.get("classification_tier")
            if tier:
                node_tags.append(tier.lower())
            for comp in c.get("affected_components", []):
                node_tags.append(comp)
            node_id = publish_node(
                title=f"Constraint {cid}: {boundary} — {condition}",
                content=content,
                node_type="constraint",
                tags=node_tags,
                extra=_generated_artifact_metadata("constraints.yaml") if generated else None,
            )
            if node_id is not None:
                count += 1
        return count
    except Exception as e:
        logger.debug("Kindex constraint publish failed: %s", e)
        return 0


def publish_components(
    component_map_yaml: str, tags: list[str] | None = None, *, generated: bool = False
) -> int:
    """Parse component_map.yaml and publish each component."""
    if not is_available() or not component_map_yaml.strip():
        return 0
    try:
        import yaml

        data = yaml.safe_load(component_map_yaml)
        if not isinstance(data, dict):
            return 0
        count = 0
        for comp in data.get("components", []):
            if not isinstance(comp, dict):
                continue
            name = comp.get("name", "?")
            desc = comp.get("description", "")
            ctype = comp.get("type", "")
            deps = comp.get("dependencies", [])
            content = f"Type: {ctype}\nDescription: {desc}\nDependencies: {', '.join(deps)}"
            node_id = publish_node(
                title=f"Component: {name}",
                content=content,
                node_type="concept",
                tags=list(tags or []) + [name],
                extra=_generated_artifact_metadata("component_map.yaml") if generated else None,
            )
            if node_id is not None:
                count += 1
        return count
    except Exception as e:
        logger.debug("Kindex component publish failed: %s", e)
        return 0


def learn_text(text: str, tags: list[str] | None = None) -> int:
    """Bulk-extract knowledge from text via kindex's extraction pipeline.

    Returns number of nodes created.
    """
    if not is_available():
        return 0
    try:
        from kindex.budget import BudgetLedger
        from kindex.extract import extract

        existing = [n["title"] for n in _store.all_nodes(limit=200)]
        extraction = extract(
            text, existing, _config, BudgetLedger(_config.ledger_path)
        )
        created = 0
        for concept in extraction.get("concepts", []):
            _store.add_node(
                title=concept["title"],
                content=concept.get("content", ""),
                node_type=concept.get("type", "concept"),
                domains=concept.get("domains", tags or []),
                prov_source=_TOOL_NAME,
                prov_activity="learn",
            )
            created += 1
        return created
    except Exception as e:
        logger.debug("Kindex learn failed: %s", e)
        return 0


# ── Code Indexing ──────────────────────────────────────────────


def index_codebase(directory: Path) -> bool:
    """Run code indexing on a directory. Prefers CLI, falls back to API.

    Returns True if indexing was performed.
    """
    if _cli_available():
        try:
            result = subprocess.run(
                ["kin", "ingest", "code", "--directory", str(directory)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
            )
            return result.returncode == 0
        except Exception as e:
            logger.debug("kin CLI ingest failed: %s", e)

    if not is_available():
        return False
    try:
        from kindex.adapters.registry import get as get_adapter

        adapter = get_adapter("code")
        if adapter and adapter.is_available():
            result = adapter.ingest(
                _store, limit=500, directory=str(directory)
            )
            return result.created > 0 or result.updated > 0
    except Exception as e:
        logger.debug("Kindex code ingest failed: %s", e)
    return False


# ── .kin/config Management ────────────────────────────────────


def read_kin_config(directory: Path) -> dict:
    """Read .kin/config from a directory. Returns empty dict if not found."""
    config_path = directory / ".kin" / "config"
    if config_path.exists():
        try:
            import yaml

            return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}
    # Legacy: .kin as a plain YAML file
    legacy = directory / ".kin"
    if legacy.is_file():
        try:
            import yaml

            return yaml.safe_load(legacy.read_text(encoding="utf-8")) or {}
        except Exception:
            pass
    return {}


def write_kin_config(directory: Path, updates: dict) -> None:
    """Merge updates into .kin/config (creates if needed)."""
    import yaml

    existing = read_kin_config(directory)
    existing.update(updates)
    kin_dir = directory / ".kin"
    kin_dir.mkdir(exist_ok=True)
    config_path = kin_dir / "config"
    config_path.write_text(
        yaml.dump(existing, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


def should_auto_index(directory: Path) -> bool | None:
    """Check .kin/config for auto_index setting.

    Returns True/False if configured, None if not set (caller should prompt).
    """
    config = read_kin_config(directory)
    return config.get("auto_index")


# ── Cleanup ───────────────────────────────────────────────────


def close() -> None:
    """Close the kindex store connection."""
    global _store, _checked
    if _store is not None:
        try:
            _store.close()
        except Exception:
            pass
        _store = None
    _checked = False
