"""Click CLI for Constrain."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import click

from .backends import create_backend
from .keyconfig import (
    ANTHROPIC_API_KEY_ENV_OVERRIDE,
    KeyConfigError,
    anthropic_api_key_env_vars,
)
from .engine import ConversationEngine, EngineConfig
from .models import Phase, Posture, Session
from .session import SessionManager
from .archive import archive_artifacts, list_archived_sessions, load_archived_artifacts
from . import kindex_integration as kindex
from .synthesizer import validate_artifacts, validate_yaml_content, write_artifacts, SynthesisArtifacts
from .boundary import (
    BOUNDARY_REGISTER_FILE,
    ERROR,
    errors as boundary_errors,
    load_boundary_register_text,
    render_boundary_register,
    validate_boundary_register,
)
from .models import ProblemModel

logger = logging.getLogger(__name__)


class SafeGroup(click.Group):
    """Click group with centralized exception handling."""

    def invoke(self, ctx: click.Context) -> None:
        try:
            super().invoke(ctx)
        except click.exceptions.Exit:
            # Click's normal control flow (--help, --version, ctx.exit(n)):
            # not an error, so let click finish it with its own exit code.
            raise
        except click.ClickException:
            raise
        except click.Abort:
            click.echo("Aborted.", err=True)
            sys.exit(1)
        except KeyboardInterrupt:
            click.echo("\nInterrupted.", err=True)
            sys.exit(130)
        except SystemExit:
            raise
        except Exception as e:
            click.echo(f"Error: {e}", err=True)
            sys.exit(1)


def ensure_api_key() -> None:
    """Validate that the required API key is set for the active backend."""
    backend_name = os.environ.get("CONSTRAIN_BACKEND", "anthropic")
    if backend_name == "anthropic":
        try:
            key_names = anthropic_api_key_env_vars()
        except KeyConfigError as exc:
            raise click.ClickException(str(exc)) from exc
        if not any(os.environ.get(name, "").strip() for name in key_names):
            raise click.ClickException(
                "No Anthropic API key set. Export "
                + " or ".join(key_names)
                + f" (key-name order is configurable via {ANTHROPIC_API_KEY_ENV_OVERRIDE}"
                " or ~/.config/constrain/config.toml)."
            )
    elif backend_name == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        base = os.environ.get("OPENAI_BASE_URL", "").strip()
        if not key and not base:
            raise click.ClickException(
                "OPENAI_API_KEY not set (or set OPENAI_BASE_URL for local models)."
            )
    elif backend_name in {"codex", "claude", "opencode", "cursor"}:
        return


def _round_options(f):
    """Shared round-limit options for commands that run sessions."""
    f = click.option(
        "--min-understand", type=int, default=None,
        help="Minimum rounds in understand phase (default: 2).",
    )(f)
    f = click.option(
        "--max-understand", type=int, default=None,
        help="Maximum rounds in understand phase (default: 10).",
    )(f)
    f = click.option(
        "--min-challenge", type=int, default=None,
        help="Minimum rounds in challenge phase (default: 2).",
    )(f)
    f = click.option(
        "--max-challenge", type=int, default=None,
        help="Maximum rounds in challenge phase (default: 10).",
    )(f)
    return f


def _resolve_int(cli_val: int | None, env_var: str, default: int) -> int:
    if cli_val is not None:
        return cli_val
    env = os.environ.get(env_var)
    if env is not None:
        try:
            v = int(env)
            if v < 1:
                raise ValueError
            return v
        except ValueError:
            raise click.ClickException(
                f"Invalid value for {env_var}: expected a positive integer, got '{env}'."
            )
    return default


def _resolve_optional_int_env(env_var: str) -> int | None:
    env = os.environ.get(env_var)
    if not env:
        return None
    try:
        value = int(env)
    except ValueError as exc:
        raise click.ClickException(
            f"Invalid value for {env_var}: expected a positive integer, got '{env}'."
        ) from exc
    if value < 1:
        raise click.ClickException(
            f"Invalid value for {env_var}: expected a positive integer, got '{env}'."
        )
    return value


def resolve_config(
    min_understand: int | None,
    max_understand: int | None,
    min_challenge: int | None,
    max_challenge: int | None,
) -> EngineConfig:
    cfg = EngineConfig(
        understand_min=_resolve_int(min_understand, "CONSTRAIN_MIN_UNDERSTAND", 2),
        understand_max=_resolve_int(max_understand, "CONSTRAIN_MAX_UNDERSTAND", 10),
        challenge_min=_resolve_int(min_challenge, "CONSTRAIN_MIN_CHALLENGE", 2),
        challenge_max=_resolve_int(max_challenge, "CONSTRAIN_MAX_CHALLENGE", 10),
    )
    if cfg.understand_max < 0:
        raise click.ClickException("max-understand cannot be negative.")
    if cfg.challenge_max < 0:
        raise click.ClickException("max-challenge cannot be negative.")
    if cfg.understand_min > cfg.understand_max:
        raise click.ClickException(
            f"min-understand ({cfg.understand_min}) cannot exceed max-understand ({cfg.understand_max})."
        )
    if cfg.challenge_min > cfg.challenge_max:
        raise click.ClickException(
            f"min-challenge ({cfg.challenge_min}) cannot exceed max-challenge ({cfg.challenge_max})."
        )
    return cfg


_ARTIFACT_NAMES = [
    "prompt.md",
    "constraints.yaml",
    "trust_policy.yaml",
    "component_map.yaml",
    "schema_hints.yaml",
    BOUNDARY_REGISTER_FILE,
]


def _archive_dir(cwd: Path) -> Path:
    """Archive directory: .constrain/archive/ under the working directory."""
    return cwd / ".constrain" / "archive"


def _kindex_prompt_and_index(cwd: Path) -> None:
    """Check kindex availability and offer code indexing on first run."""
    if not kindex.is_available():
        return

    auto = kindex.should_auto_index(cwd)
    if auto is True:
        click.echo("Kindex: auto-indexing codebase...")
        kindex.index_codebase(cwd)
    elif auto is None:
        # Not configured — prompt
        choice = click.prompt(
            "Kindex detected. Index this codebase for cross-session context?",
            type=click.Choice(["y", "n", "always", "never"], case_sensitive=False),
            default="y",
        )
        if choice in ("y", "always"):
            click.echo("Indexing codebase...")
            kindex.index_codebase(cwd)
        if choice == "always":
            kindex.write_kin_config(cwd, {"auto_index": True})
            click.echo("  Saved to .kin/config (auto_index: true)")
        elif choice == "never":
            kindex.write_kin_config(cwd, {"auto_index": False})
            click.echo("  Saved to .kin/config (auto_index: false)")
    # auto is False → skip silently


def _project_topic(cwd: Path) -> str:
    """Use explicit project identity, then repository identity, not a run folder."""
    override = os.environ.get("CONSTRAIN_PROJECT", "").strip()
    if override:
        return override
    for directory in (cwd, *cwd.parents):
        name = kindex.read_kin_config(directory).get("name")
        if name:
            return name
        if (directory / ".git").exists():
            return directory.name
    return cwd.parent.name if cwd.name in {"constrain", ".constrain"} else cwd.name


def _auto_prime_previous(engine: ConversationEngine, cwd: Path) -> None:
    """Prime the engine with previous artifacts and kindex context.

    Sources (in order):
    1. Kindex graph context for the project topic
    2. Most recent archived constrain session artifacts
    """
    parts = []

    # 1. Kindex graph context
    if kindex.is_available():
        topic = _project_topic(cwd)
        graph_context = kindex.fetch_context(f"{topic} constraints boundaries")
        if graph_context.strip():
            parts.append(f"=== Kindex Graph Context ===\n{graph_context}")
            click.echo(f"Loaded kindex context for '{topic}'.")

    # 2. Archived artifacts
    archive_base = _archive_dir(cwd)
    sessions = list_archived_sessions(archive_base)
    slug = str(sessions[0]["slug"]) if sessions else "project"
    previous = load_archived_artifacts(archive_base, slug) if sessions else {}
    if previous:
        for name in ("constraints.yaml", "prompt.md", "trust_policy.yaml",
                     "component_map.yaml", "schema_hints.yaml"):
            content = previous.get(name, "")
            if content.strip():
                parts.append(f"=== Previous {name} ===\n{content}")
        # The register is loaded typed (records re-anchored by code), never
        # re-extracted by the LLM from text.
        register_text = previous.get(BOUNDARY_REGISTER_FILE, "")
        if register_text.strip():
            loaded = engine.load_prior_register(register_text)
            if loaded:
                click.echo(f"Loaded {loaded} boundary entr{'y' if loaded == 1 else 'ies'} from the previous register.")

    if not parts:
        return

    if previous:
        click.echo(f"Found previous artifacts ({slug}). Priming with prior context...")

    import tempfile
    context = (
        f"# Prior Context for {slug}\n\n"
        "The following context comes from the kindex knowledge graph and/or a previous\n"
        "constrain session for this project. Reference it when relevant — build on\n"
        "existing constraints rather than contradicting them, unless the user indicates\n"
        "otherwise.\n\n"
        + "\n\n".join(parts)
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", prefix="prior_", delete=False, encoding="utf-8"
    ) as f:
        f.write(context)
        tmp_path = Path(f.name)
    try:
        sources = [f".constrain/archive/{slug}"] if previous else []
        if any(p.startswith("=== Kindex") for p in parts):
            sources.insert(0, "kindex graph context")
        result = engine.prime_with_document(
            tmp_path, source_label="Prior context (" + ", ".join(sources) + ")"
        )
        click.echo(
            f"  Primed with {result['extracted_count']} items from prior context."
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def _kindex_publish_artifacts(session: Session) -> None:
    """Publish completed session artifacts to kindex (if available)."""
    if not kindex.is_available():
        return
    try:
        published = 0
        # Publish individual constraints as constraint nodes
        if session.constraints_yaml:
            published += kindex.publish_constraints(session.constraints_yaml, generated=True)
        # Publish components from component_map
        if session.component_map_yaml:
            published += kindex.publish_components(session.component_map_yaml, generated=True)
        # Retain the briefing in prompt.md; publish only its generated-artifact reference.
        if session.problem_model.system_description:
            node_id = kindex.publish_system_briefing(
                session.problem_model.system_description, session.prompt_md or ""
            )
            if node_id is not None:
                published += 1
        if published:
            click.echo(f"\nPublished {published} item(s) to kindex.")
    except Exception as e:
        logger.debug("Kindex publish failed: %s", e)


def _run_engine(
    session: Session,
    mgr: SessionManager,
    config: EngineConfig,
    prime_paths: list[Path] | None = None,
    backend_name: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> None:
    """Create engine and run session, then write artifacts on completion."""
    backend = create_backend(backend=backend_name, model=model, max_tokens=max_tokens)
    engine = ConversationEngine(session=session, session_mgr=mgr, backend=backend, config=config)

    # Kindex: first-run indexing prompt (only for new sessions)
    if session.round == 0:
        _kindex_prompt_and_index(Path.cwd())

    # Document priming: kindex context + previous artifacts + user files + interactive
    if prime_paths or session.round == 0:
        if session.round == 0:
            _auto_prime_previous(engine, Path.cwd())

        has_paths = bool(prime_paths)
        if has_paths:
            engine.prime_interactive(initial_paths=prime_paths)
        elif session.round == 0:
            if click.confirm("Prime with documents before starting?", default=False):
                engine.prime_interactive()

    engine.run_session()

    if session.phase == Phase.complete and session.prompt_md:
        cwd = Path.cwd()
        # Archive existing artifacts into .constrain/archive/<slug>/
        subdir, archived = archive_artifacts(
            cwd,
            _ARTIFACT_NAMES,
            archive_base=_archive_dir(cwd),
            slug_source_priority=["prompt.md", "constraints.yaml"],
        )
        if archived:
            click.echo(f"\nArchived previous artifacts to {subdir.name}/:")
            for orig, dest in archived:
                click.echo(f"  {orig.name}")

        register_yaml = _session_register_yaml(session)
        written = write_artifacts(
            session.prompt_md,
            session.constraints_yaml,
            cwd,
            overwrite=False,
            trust_policy_yaml=session.trust_policy_yaml,
            component_map_yaml=session.component_map_yaml,
            schema_hints_yaml=session.schema_hints_yaml,
            boundary_register_yaml=register_yaml,
        )
        click.echo(f"\nArtifacts written:")
        for p in written:
            click.echo(f"  {p}")
        if register_yaml:
            flagged = boundary_errors(
                validate_boundary_register(load_boundary_register_text(register_yaml), cwd)
            )
            if flagged:
                click.echo(
                    f"\n{BOUNDARY_REGISTER_FILE}: {len(flagged)} boundary error(s) flagged — "
                    "'constrain validate' fails until each is resolved:"
                )
                for f in flagged:
                    click.echo(f"  {f}")

        # Publish artifacts to kindex (if available)
        _kindex_publish_artifacts(session)


@click.group(cls=SafeGroup, invoke_without_command=True)
@_round_options
@click.option(
    "--prime", "-p", multiple=True, type=click.Path(exists=True),
    help="Document(s) to ingest before the interview. Repeat for multiple files.",
)
@click.option(
    "--backend", "-b", default=None,
    help=(
        "LLM backend: anthropic (default), openai, codex, claude, "
        "opencode, cursor. Env: CONSTRAIN_BACKEND."
    ),
)
@click.option(
    "--model", "-m", default=None,
    help="Model name override. Env: CONSTRAIN_MODEL.",
)
@click.option(
    "--max-tokens",
    type=int,
    default=None,
    help="Maximum output tokens per backend call. Env: CONSTRAIN_MAX_TOKENS.",
)
@click.pass_context
def cli(
    ctx,
    min_understand,
    max_understand,
    min_challenge,
    max_challenge,
    prime,
    backend,
    model,
    max_tokens,
):
    """Constrain: find the boundary between specification and intent."""
    if backend:
        os.environ["CONSTRAIN_BACKEND"] = backend
    if model:
        os.environ["CONSTRAIN_MODEL"] = model
    if max_tokens is not None:
        if max_tokens < 1:
            raise click.ClickException("max-tokens must be a positive integer.")
        os.environ["CONSTRAIN_MAX_TOKENS"] = str(max_tokens)

    if ctx.invoked_subcommand is not None:
        return

    ensure_api_key()
    config = resolve_config(min_understand, max_understand, min_challenge, max_challenge)
    mgr = SessionManager(Path.cwd())

    incomplete = mgr.find_latest_incomplete()
    if incomplete and not prime:
        click.echo(f"Incomplete session found: {incomplete.id[:8]}...")
        click.echo(f"  Phase: {incomplete.phase.value}")
        click.echo(
            f"  Rounds: {incomplete.understand_rounds} understand, "
            f"{incomplete.challenge_rounds} challenge"
        )
        choice = click.prompt(
            "Resume this session? [y/n/list]",
            type=click.Choice(["y", "n", "list"], case_sensitive=False),
            default="y",
        )
        if choice == "list":
            _do_list(mgr)
            return
        if choice == "y":
            _run_engine(
                incomplete,
                mgr,
                config,
                backend_name=backend,
                model=model,
                max_tokens=max_tokens,
            )
            return

    session = mgr.create()
    mgr.save(session)
    _run_engine(
        session,
        mgr,
        config,
        prime_paths=[Path(p) for p in prime],
        backend_name=backend,
        model=model,
        max_tokens=max_tokens,
    )


@cli.command("new")
@_round_options
@click.option(
    "--prime", "-p", multiple=True, type=click.Path(exists=True),
    help="Document(s) to ingest before the interview.",
)
def cmd_new(min_understand, max_understand, min_challenge, max_challenge, prime):
    """Start a new session (ignores incomplete sessions)."""
    ensure_api_key()
    config = resolve_config(min_understand, max_understand, min_challenge, max_challenge)
    backend_name = os.environ.get("CONSTRAIN_BACKEND")
    model = os.environ.get("CONSTRAIN_MODEL")
    max_tokens = _resolve_optional_int_env("CONSTRAIN_MAX_TOKENS")
    mgr = SessionManager(Path.cwd())
    session = mgr.create()
    mgr.save(session)
    _run_engine(
        session,
        mgr,
        config,
        prime_paths=[Path(p) for p in prime],
        backend_name=backend_name,
        model=model,
        max_tokens=max_tokens,
    )


@cli.command("resume")
@click.argument("session_id", required=False)
def cmd_resume(session_id):
    """Resume an incomplete session."""
    ensure_api_key()
    mgr = SessionManager(Path.cwd())

    if session_id == "":
        raise click.ClickException("Session '' not found.")
    if session_id is not None:
        try:
            session = mgr.load(session_id)
        except FileNotFoundError:
            raise click.ClickException(f"Session '{session_id}' not found.")
        except ValueError as e:
            raise click.ClickException(f"Could not load session '{session_id}': {e}")
        if session.phase == Phase.complete:
            raise click.ClickException(
                f"Session '{session_id}' is already completed. "
                "Use 'constrain show' to view its artifacts."
            )
    else:
        session = mgr.find_latest_incomplete()
        if session is None:
            raise click.ClickException(
                "No incomplete sessions found. Use 'constrain new' to start one."
            )

    config = resolve_config(None, None, None, None)
    backend_name = os.environ.get("CONSTRAIN_BACKEND")
    model = os.environ.get("CONSTRAIN_MODEL")
    max_tokens = _resolve_optional_int_env("CONSTRAIN_MAX_TOKENS")
    _run_engine(session, mgr, config, backend_name=backend_name, model=model, max_tokens=max_tokens)


@cli.command("show")
def cmd_show():
    """Display artifacts from the most recent completed session."""
    mgr = SessionManager(Path.cwd())
    sessions = mgr.list_all()
    completed = [s for s in sessions if s["is_complete"]]
    if not completed:
        raise click.ClickException("No completed sessions found. Use 'constrain' to start one.")

    latest = completed[0]
    session = mgr.load(latest["id"])

    if not session.prompt_md:
        raise click.ClickException(
            f"Artifacts not found in session {session.id[:8]}. They may not have been generated."
        )

    click.echo("=== prompt.md ===\n")
    click.echo(session.prompt_md)
    click.echo("\n=== constraints.yaml ===\n")
    click.echo(session.constraints_yaml)
    if session.trust_policy_yaml:
        click.echo("\n=== trust_policy.yaml ===\n")
        click.echo(session.trust_policy_yaml)
    if session.component_map_yaml:
        click.echo("\n=== component_map.yaml ===\n")
        click.echo(session.component_map_yaml)
    if session.schema_hints_yaml:
        click.echo("\n=== schema_hints.yaml ===\n")
        click.echo(session.schema_hints_yaml)
    register_yaml = _session_register_yaml(session)
    if register_yaml:
        click.echo(f"\n=== {BOUNDARY_REGISTER_FILE} ===\n")
        click.echo(register_yaml)


@cli.command("list")
def cmd_list():
    """List all sessions."""
    mgr = SessionManager(Path.cwd())
    _do_list(mgr)


def _do_list(mgr: SessionManager) -> None:
    sessions = mgr.list_all()
    if not sessions:
        raise click.ClickException("No sessions found. Use 'constrain' to start one.")

    # IDs are copy/paste inputs to `constrain resume <id>`, not display prefixes.
    id_width = max(10, max(len(s["id"]) for s in sessions))
    click.echo(f"{'ID':<{id_width}} {'PHASE':<12} {'ROUNDS':<10} {'POSTURE':<10} {'UPDATED'}")
    click.echo("-" * (55 + id_width))
    for s in sessions:
        sid = s["id"]
        phase = s["phase"]
        rounds = s["understand_rounds"] + s["challenge_rounds"]
        posture = "***"
        updated = s["updated_at"][:19]
        click.echo(f"{sid:<{id_width}} {phase:<12} {rounds:<10} {posture:<10} {updated}")


@cli.command("export")
@click.option(
    "--format", "-f", "fmt", required=True,
    type=click.Choice(["baton", "pact", "arbiter", "ledger"], case_sensitive=False),
    help="Target format: baton, pact, arbiter, or ledger.",
)
def cmd_export(fmt):
    """Export artifacts as skeletons for downstream tools."""
    import yaml as pyyaml

    mgr = SessionManager(Path.cwd())
    sessions = mgr.list_all()
    completed = [s for s in sessions if s["is_complete"]]
    if not completed:
        raise click.ClickException("No completed sessions found.")

    session = mgr.load(completed[0]["id"])

    cwd = Path.cwd()
    # Render all outputs before archiving existing files. An invalid source
    # artifact must not move the user's current export out of place.
    exports: dict[str, str] = {}
    flagged = []

    if fmt == "baton":
        if not session.component_map_yaml:
            raise click.ClickException("No component_map.yaml in session. Cannot export baton skeleton.")
        try:
            cm = pyyaml.safe_load(session.component_map_yaml)
        except pyyaml.YAMLError as e:
            raise click.ClickException(f"Invalid component_map.yaml: {e}")

        baton = {
            "version": "1.0",
            "generated_from": "constrain",
            "nodes": [],
            "edges": [],
        }
        for comp in (cm or {}).get("components", []):
            baton["nodes"].append({
                "name": comp.get("name"),
                "type": comp.get("type"),
                "port": comp.get("port"),
                "protocol": comp.get("protocol"),
                **({"data_access": comp["data_access"]} if "data_access" in comp else {}),
            })
        for edge in (cm or {}).get("edges", []):
            baton["edges"].append({
                "from": edge.get("from"),
                "to": edge.get("to"),
                "protocol": edge.get("protocol"),
            })

        exports["baton.yaml"] = pyyaml.dump(baton, default_flow_style=False, sort_keys=False)

    elif fmt == "pact":
        if not session.prompt_md:
            raise click.ClickException("No prompt.md in session. Cannot export pact skeleton.")
        # Extract system description for the task summary
        pm = session.problem_model
        task_lines = [
            "# Task",
            "",
            f"## System: {pm.system_description or 'TBD'}",
            "",
            "## Goal",
            "",
            "(Fill in the specific implementation goal)",
            "",
            "## Context",
            "",
            "See prompt.md for full system briefing.",
            "",
        ]
        if pm.acceptance_criteria:
            task_lines.append("## Acceptance Criteria")
            task_lines.append("")
            for ac in pm.acceptance_criteria:
                task_lines.append(f"- {ac}")
            task_lines.append("")

        # Pact reads boundary_register.yaml at the project root. Write it
        # verbatim (code-generated; never re-dumped through a sanitizer).
        register_yaml = _session_register_yaml(session) or render_boundary_register([])
        register_findings = validate_boundary_register(
            load_boundary_register_text(register_yaml), cwd
        )
        flagged = boundary_errors(register_findings)
        task_lines.extend([
            "## Boundary Register",
            "",
            f"See {BOUNDARY_REGISTER_FILE}: every identifier crossing a boundary, the exact "
            "literal each side uses, and the record that shows it. Do not assume any value "
            "not recorded there.",
            "",
        ])
        if flagged:
            task_lines.append(f"Unresolved ({len(flagged)}):")
            task_lines.append("")
            for f in flagged:
                task_lines.append(f"- {f}")
            task_lines.append("")

        exports["task.md"] = "\n".join(task_lines)
        exports[BOUNDARY_REGISTER_FILE] = register_yaml

    elif fmt == "arbiter":
        if not session.trust_policy_yaml:
            raise click.ClickException("No trust_policy.yaml in session. Cannot export arbiter skeleton.")
        try:
            tp = pyyaml.safe_load(session.trust_policy_yaml)
        except pyyaml.YAMLError as e:
            raise click.ClickException(f"Invalid trust_policy.yaml: {e}")

        arbiter = {
            "version": "1.0",
            "generated_from": "constrain",
            "trust": (tp or {}).get("trust", {}),
            "classifications": (tp or {}).get("classifications", []),
            "soak": (tp or {}).get("soak", {}),
            "authority_map": (tp or {}).get("authority_map", []),
            "human_gates": (tp or {}).get("human_gates", {}),
        }
        exports["arbiter.yaml"] = pyyaml.dump(arbiter, default_flow_style=False, sort_keys=False)

    elif fmt == "ledger":
        if not session.schema_hints_yaml:
            raise click.ClickException("No schema_hints.yaml in session. Cannot export ledger skeleton.")
        try:
            sh = pyyaml.safe_load(session.schema_hints_yaml)
        except pyyaml.YAMLError as e:
            raise click.ClickException(f"Invalid schema_hints.yaml: {e}")

        # Re-emit the schema_hints as the ledger skeleton
        ledger = {
            "version": "1.0",
            "generated_from": "constrain",
            "storage_backends": (sh or {}).get("storage_backends", []),
            "field_hints": (sh or {}).get("field_hints", []),
        }
        exports["schema_hints.yaml"] = pyyaml.dump(ledger, default_flow_style=False, sort_keys=False)

    export_files = list(exports)
    subdir, archived = archive_artifacts(
        cwd,
        export_files,
        archive_base=_archive_dir(cwd),
        slug_source_priority=export_files,
    )
    if archived:
        for orig, _dest in archived:
            click.echo(f"Archived {orig.name} to {subdir.name}/")
    for filename, content in exports.items():
        out = cwd / filename
        out.write_text(content, encoding="utf-8")
        click.echo(f"Written: {out}")
    if flagged:
        click.echo(f"  ({len(flagged)} boundary error(s); run 'constrain boundary verify')")


@cli.command("validate")
def cmd_validate():
    """Validate all artifacts for internal consistency."""
    root = Path.cwd()
    mgr = SessionManager(root)
    sessions = mgr.list_all()
    completed = [s for s in sessions if s["is_complete"]]
    if not completed:
        raise click.ClickException("No completed sessions found.")

    session = mgr.load(completed[0]["id"])
    # A session without any working artifacts can still be validated on its own.
    constraints = session.constraints_yaml
    if any((root / name).is_file() for name in _ARTIFACT_NAMES):
        try:
            constraints = (root / "constraints.yaml").read_text(encoding="utf-8")
        except FileNotFoundError:
            constraints = None
        except (OSError, UnicodeError) as e:
            raise click.ClickException(f"constraints.yaml: cannot read - {e}") from e

    artifacts = SynthesisArtifacts(
        prompt_md=session.prompt_md,
        constraints_yaml=constraints or "",
        trust_policy_yaml=session.trust_policy_yaml,
        component_map_yaml=session.component_map_yaml,
        schema_hints_yaml=session.schema_hints_yaml,
    )

    # Validate YAML
    errors = []
    for name, content in [
        ("constraints.yaml", constraints),
        ("trust_policy.yaml", artifacts.trust_policy_yaml),
        ("component_map.yaml", artifacts.component_map_yaml),
        ("schema_hints.yaml", artifacts.schema_hints_yaml),
    ]:
        if content is None:
            errors.append(f"{name}: missing")
            click.echo(f"  {name}: missing")
        elif content:
            try:
                validate_yaml_content(content, name)
                click.echo(f"  {name}: valid YAML")
            except ValueError as e:
                errors.append(str(e))
                click.echo(f"  {name}: INVALID - {e}")
        else:
            click.echo(f"  {name}: (empty)")

    # Cross-validate
    if not errors:
        warnings = validate_artifacts(artifacts)
        if warnings:
            click.echo(f"\n{len(warnings)} warning(s):")
            for w in warnings:
                click.echo(f"  - {w}")
        else:
            click.echo("\nNo cross-validation warnings.")

    # Boundary register: mechanical verification against the project root.
    boundary_failures = _report_boundary_register(_session_register_yaml(session), Path.cwd())

    # Check prompt.md sections
    if artifacts.prompt_md:
        missing_sections = []
        if "## Trust and Authority Model" not in artifacts.prompt_md:
            missing_sections.append("Trust and Authority Model")
        if "## Component Topology" not in artifacts.prompt_md:
            missing_sections.append("Component Topology")
        if missing_sections:
            click.echo(f"\nprompt.md missing sections: {', '.join(missing_sections)}")
        else:
            click.echo("\nprompt.md: all required sections present")

    if errors or boundary_failures:
        parts = []
        if errors:
            parts.append(f"{len(errors)} validation error(s)")
        if boundary_failures:
            parts.append(f"{boundary_failures} boundary error(s)")
        raise click.ClickException(" and ".join(parts) + " found.")
    click.echo("\nValidation passed.")


def _session_register_yaml(session) -> str:
    """The session's register artifact; rendered from the model for older sessions."""
    text = getattr(session, "boundary_register_yaml", "")
    if isinstance(text, str) and text.strip():
        return text
    pm = getattr(session, "problem_model", None)
    if isinstance(pm, ProblemModel) and pm.boundary_register:
        return render_boundary_register(pm.boundary_register)
    return ""


def _report_boundary_register(register_yaml: str, project_root: Path, *, required: bool = False) -> int:
    """Print boundary findings; return the number of errors (0 = pass)."""
    if not register_yaml:
        if required:
            click.echo(f"  {BOUNDARY_REGISTER_FILE}: missing")
            return 1
        click.echo(f"\n  {BOUNDARY_REGISTER_FILE}: (empty)")
        return 0
    try:
        data = load_boundary_register_text(register_yaml)
    except ValueError as e:
        click.echo(f"\n  {BOUNDARY_REGISTER_FILE}: INVALID - {e}")
        return 1
    findings = validate_boundary_register(data, project_root)
    errs = [f for f in findings if f.severity == ERROR]
    warns = [f for f in findings if f.severity != ERROR]
    entries = data.get("entries") or []
    count = len(entries) if isinstance(entries, list) else 0
    if errs:
        click.echo(f"\n{BOUNDARY_REGISTER_FILE}: {len(errs)} error(s) in {count} entr{'y' if count == 1 else 'ies'}:")
        for f in errs:
            click.echo(f"  - {f}")
    else:
        click.echo(f"\n{BOUNDARY_REGISTER_FILE}: {count} entr{'y' if count == 1 else 'ies'} verified")
    for f in warns:
        click.echo(f"  - {f}")
    return len(errs)


@cli.group("boundary")
def cmd_boundary():
    """Verify the boundary register (exact cross-boundary identifiers)."""


@cmd_boundary.command("verify")
@click.argument("register_file", required=False, default=BOUNDARY_REGISTER_FILE,
                type=click.Path(dir_okay=False))
@click.option("--root", "root", type=click.Path(file_okay=False, exists=True), default=None,
              help="Project root that record paths are relative to (default: the register's directory).")
def cmd_boundary_verify(register_file, root):
    """Verify REGISTER_FILE (default ./boundary_register.yaml); non-zero exit on any error.

    No LLM is involved: every record is re-read, re-hashed, and checked for
    the exact literal. Suitable for CI.
    """
    path = Path(register_file)
    if not path.is_file():
        raise click.ClickException(f"{path} not found.")
    project_root = Path(root) if root else path.resolve().parent
    failures = _report_boundary_register(
        path.read_text(encoding="utf-8"), project_root, required=True
    )
    if failures:
        raise click.ClickException(f"{failures} boundary error(s) found.")


@cli.command("archive")
@click.argument("subcommand", required=False, default="list",
                type=click.Choice(["list", "show"], case_sensitive=False))
@click.argument("slug", required=False, default=None)
def cmd_archive(subcommand, slug):
    """List or inspect archived artifact sessions.

    \b
    constrain archive              List all archived sessions
    constrain archive list         Same as above
    constrain archive show <slug>  Show contents of an archived session
    """
    archive_base = _archive_dir(Path.cwd())
    sessions = list_archived_sessions(archive_base)

    if subcommand == "list":
        if not sessions:
            click.echo("No archived sessions.")
            return
        click.echo(f"{'SLUG':<30} {'FILES':<6} {'PATH'}")
        click.echo("-" * 70)
        for s in sessions:
            click.echo(f"{s['slug']:<30} {len(s['files']):<6} {s['path']}")

    elif subcommand == "show":
        if not slug:
            raise click.ClickException("Specify a slug: constrain archive show <slug>")
        if not any(s["slug"] == slug for s in sessions):
            raise click.ClickException(f"No archived session with slug '{slug}'.")
        artifacts = load_archived_artifacts(archive_base, slug)
        if not artifacts:
            click.echo(f"No readable artifacts in archived session '{slug}'.")
        for name, content in sorted(artifacts.items()):
            click.echo(f"=== {name} ===\n")
            click.echo(content)
            click.echo()


@cli.command("mcp-server")
@click.option("--project-dir", type=click.Path(exists=True), default=None,
              help="Project directory (default: cwd).")
def cmd_mcp_server(project_dir):
    """Run the Constrain MCP server (stdio transport)."""
    if project_dir:
        os.environ["CONSTRAIN_PROJECT_DIR"] = str(project_dir)
    from .mcp_server import main as mcp_main
    mcp_main()


def main() -> None:
    """Entry point for the constrain CLI."""
    cli()
