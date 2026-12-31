"""Pact exports must preserve the accepted criteria and each previous export."""

import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from constrain.boundary import BOUNDARY_REGISTER_FILE, render_boundary_register
from constrain.cli import cli
from constrain.engine import ConversationEngine, EngineConfig
from constrain.models import Phase, Posture, ProblemModel, Session
from constrain.session import SessionManager

TASK = Path("task.md")
REGISTER = Path(BOUNDARY_REGISTER_FILE)
ARCHIVE = Path(".constrain/archive")
SESSIONS = Path(".constrain/sessions")
OLD = "Keep 3 drafts."
NEW = "Keep 7 drafts."
LITERAL = "Keep the ``` marker."
FEEDBACK = f"Replace all acceptance criteria with just this one: {NEW}"
ODDS = {
    "add": 8, "duplicate": 5, "remove": 6, "replace": 8, "near": 4, "clear": 4,
    "accept": 10, "revise": 9, "cut": 4, "literal": 3, "object": 3,
    "missing": 3, "bad-yaml": 3, "export": 15, "repeat": 6, "wrong": 3,
    "interrupt": 3, "overlap": 3,
}


def _briefing(items: tuple[str, ...]) -> str:
    bullets = "\n".join(f"- {item}" for item in items)
    return f"# Drafts\n\n## Done When\n\n{bullets}".strip()


def _artifacts(items: tuple[str, ...]) -> str:
    return (
        f"--- PROMPT ---\n{_briefing(items)}\n"
        "--- CONSTRAINTS ---\nconstraints: []\n"
        "--- TRUST_POLICY ---\ntrust: {}\n"
        "--- COMPONENT_MAP ---\ncomponents: []\n"
        "--- SCHEMA_HINTS ---\nfield_hints: []\n"
    )


class _Replies:
    def __init__(self, session: Session, answers: list[str | None], feedback: str) -> None:
        self.session = session
        self.answers = iter(answers)
        self.feedback = feedback
        self.criteria: list[str] = []

    def complete(
        self, system: str, messages: list[dict], max_tokens: int | None = None
    ) -> str:
        self.criteria = self.session.problem_model.acceptance_criteria.copy()
        answer = next(self.answers)
        if answer is None:
            raise KeyboardInterrupt
        return answer

    def display(self, text: str) -> None:
        pass

    def prompt(self, prefix: str) -> str:
        return self.feedback


def _targets() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (TASK, REGISTER) if p.exists()}


def _archives() -> dict[str, dict[str, bytes]]:
    return {
        folder.name: {p.name: p.read_bytes() for p in folder.iterdir()}
        for folder in ARCHIVE.glob("*")
    }


def _criteria() -> tuple[str, ...]:
    task = TASK.read_text(encoding="utf-8")
    head, _, register = task.partition("## Boundary Register")
    assert REGISTER.name in register
    section = head.partition("## Acceptance Criteria")[2]
    return tuple(line[2:] for line in section.splitlines() if line.startswith("- "))


class _Project:
    def __init__(self) -> None:
        Path(".gitignore").write_text(".constrain/\n", encoding="utf-8")
        self.manager = SessionManager(Path.cwd())
        model = ProblemModel(system_description="Drafts", acceptance_criteria=[OLD])
        self.manager.save(Session(
            id="draft", posture=Posture.critic, phase=Phase.challenge, problem_model=model,
        ))
        self.items: tuple[str, ...] = (OLD,)
        self.saved = {"draft": False}
        self.latest: tuple[tuple[str, ...], bytes] | None = None
        self.current: dict[str, bytes] = {}
        self.history: dict[str, dict[str, bytes]] = {}

    def edit(self, action: str) -> None:
        draft = self.manager.load("draft")
        first = self.items[:1] or (OLD,)
        remove, add = {
            "add": ((), ("List drafts in order.", "Preserve Δ.")),
            "duplicate": (first, first * 2),
            "remove": (first, ()),
            "replace": (first, ("Keep 5 drafts.",)),
            "near": ((first[0].swapcase(),), ()),
            "clear": (self.items, ()),
        }[action]
        draft.problem_model.apply_update({
            "remove": {"acceptance_criteria": list(remove)},
            "acceptance_criteria": list(add),
        })
        self.manager.save(draft)
        kept = tuple(item for item in self.items if item not in remove)
        self.items = tuple(dict.fromkeys(kept + add))

    def _synthesize(self, session: Session, action: str) -> tuple[str, ...]:
        expected = self.items
        answers: list[str | None] = []
        feedback = ""
        if action in ("literal", "object"):
            session.phase = Phase.challenge
            update: dict = {"acceptance_criteria": [{"text": NEW}]}
            if action == "literal":
                expected = (LITERAL,)
                update = {
                    "remove": {"acceptance_criteria": list(self.items)},
                    "acceptance_criteria": [LITERAL],
                }
            packet = {"ready_to_proceed": True, "problem_model_update": update}
            answers.append(f"```json\n{json.dumps(packet)}\n```")
        answers.append(_artifacts(expected))
        if action in ("revise", "cut"):
            expected = (NEW,)
            feedback = FEEDBACK
            answers.append(None if action == "cut" else _artifacts(expected))
        replies = _Replies(session, answers, feedback)
        engine = ConversationEngine(
            session, self.manager, backend=replies, io=replies,
            config=EngineConfig(challenge_min=1, challenge_max=1),
        )
        if action == "cut":
            with pytest.raises(SystemExit) as stopped:
                engine.run_session()
            assert stopped.value.code == 0
            assert session.phase == Phase.synthesize
        else:
            engine.run_session()
            assert session.phase == Phase.complete
            assert session.prompt_md == _briefing(expected)
        if action == "literal":
            # A canned briefing could otherwise mask a lost interview update.
            assert replies.criteria == [LITERAL]
        if feedback:
            assert session.conversation[-1].content == feedback
        return expected

    def finish(self, action: str) -> Session:
        # Finish a copy so another revision can start from the editable draft.
        session = Session(
            id=f"run-{len(self.saved)}", posture=Posture.critic, phase=Phase.synthesize,
            problem_model=self.manager.load("draft").problem_model,
        )
        expected = self.items
        if action in ("missing", "bad-yaml", "overlap"):
            session.phase = Phase.complete
            session.prompt_md = "" if action == "missing" else _briefing(expected)
            session.boundary_register_yaml = "# snapshot\n" + render_boundary_register([])
            if action == "bad-yaml":
                session.boundary_register_yaml = "entries: ["
            if action == "overlap":
                replace = Path.replace

                def interleave(path: Path, target: Path) -> Path:
                    # The staged completion must not displace the last committed one.
                    with patch.object(Path, "replace", replace):
                        self.export("export")
                    return replace(path, target)

                with patch.object(Path, "replace", autospec=True, side_effect=interleave) as swap:
                    self.manager.save(session)
                swap.assert_called_once()
            else:
                self.manager.save(session)
        else:
            expected = self._synthesize(session, action)

        self.saved[session.id] = action != "cut"
        if action in ("missing", "bad-yaml"):
            self.latest = None
        elif action != "cut":
            self.latest = expected, session.boundary_register_yaml.encode()
        return session

    def export(self, action: str) -> None:
        args = ["export", "--format", "pact"]
        if action == "wrong":
            args[-1] = "invalid"
        elif action == "repeat":
            args = ["export", "-f", "pact"]
        before = {p: p.read_bytes() for p in SESSIONS.iterdir()}
        if action == "interrupt":
            with patch("constrain.cli.archive_artifacts", side_effect=KeyboardInterrupt) as archive:
                result = CliRunner().invoke(cli, args)
            if self.latest is not None:
                archive.assert_called_once()
        else:
            result = CliRunner().invoke(cli, args)
        assert {p: p.read_bytes() for p in SESSIONS.iterdir()} == before
        if self.latest is None or action in ("wrong", "interrupt"):
            assert result.exit_code != 0, result.output
        else:
            assert result.exit_code == 0, result.output
            items, register = self.latest
            if self.current:
                added = _archives().keys() - self.history.keys()
                assert len(added) == 1
                self.history[added.pop()] = self.current
            self.current = _targets()
            assert self.current.keys() == {TASK.name, REGISTER.name}
            assert self.current[REGISTER.name] == register
            assert _criteria() == items
        self.check_files()

    def check_files(self) -> None:
        assert _targets() == self.current
        assert _archives() == self.history
        assert ARCHIVE.exists() == bool(self.history)

    def step(self, action: str) -> None:
        if action in ("add", "duplicate", "remove", "replace", "near", "clear"):
            self.edit(action)
        elif action in ("export", "repeat", "wrong", "interrupt"):
            self.export(action)
            if action == "repeat":
                prior = self.current
                self.export(action)
                assert self.current == prior
        else:
            session = self.finish(action)
            if action == "object":
                raw = json.loads((SESSIONS / f"{session.id}.json").read_bytes())
                assert raw["problem_model"]["acceptance_criteria"] == list(self.items)
            saved = self.manager.load(session.id)
            assert saved == session
            if action == "literal":
                assert saved.problem_model.acceptance_criteria == [LITERAL]
        assert {s["id"]: s["is_complete"] for s in self.manager.list_all()} == self.saved
        assert self.manager.load("draft").problem_model.acceptance_criteria == list(self.items)
        self.check_files()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Project]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONSTRAIN_KINDEX", "off")
    monkeypatch.setattr(
        ConversationEngine, "_call_api",
        lambda self, system, messages: self.backend.complete(system, messages),
    )
    # Export orders completed sessions by updated_at, even on a coarse clock.
    ticks = count()
    with patch("constrain.models.datetime") as clock:
        clock.now.side_effect = lambda tz: (
            datetime(2025, 1, 1, tzinfo=tz) + timedelta(seconds=next(ticks))
        )
        yield _Project()


@pytest.mark.parametrize("action", ["export", "repeat", "overlap"])
def test_revision_exports_only_replacement(project: _Project, action: str) -> None:
    project.step("revise")
    project.step(action)
    assert _criteria() == (NEW,)
    assert OLD not in TASK.read_text(encoding="utf-8")


def _export_revision(
    project: _Project, briefing: str, items: tuple[str, ...] = (OLD,)
) -> str:
    session = Session(
        posture=Posture.critic, phase=Phase.synthesize,
        problem_model=ProblemModel(acceptance_criteria=list(items)),
    )
    draft = _artifacts(items)
    revised = draft.replace(_briefing(items), briefing, 1)
    replies = _Replies(session, [draft, revised], "Revise the Done When section.")
    ConversationEngine(session, project.manager, backend=replies, io=replies).run_session()
    saved = project.manager.load(session.id)
    assert saved.phase == Phase.complete
    assert saved.prompt_md == briefing.strip()
    result = CliRunner().invoke(cli, ["export", "-f", "pact"])
    assert result.exit_code == 0, result.output
    return TASK.read_bytes().decode()


@pytest.mark.parametrize(
    ("briefing", "expected"),
    [
        pytest.param(
            f"## Done When\n- {NEW}\n## Notes\n- Archive drafts.",
            f"- {NEW}", id="peer-heading",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n### Ordering\n- List drafts in order.\n"
            "## Notes\n- Archive drafts.",
            f"- {NEW}\n### Ordering\n- List drafts in order.", id="nested-heading",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n\n<!--\n## Done When\n- Hidden draft.\n-->",
            f"- {NEW}", id="commented-draft",
        ),
        pytest.param(
            f"Done When\n---------\n- {NEW}",
            f"- {NEW}", id="underlined-title",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n\nNotes\n=====\n- Archive drafts.",
            f"- {NEW}", id="underlined-boundary",
        ),
        pytest.param(
            f"  aCCEPTANCE\tCriteria:\r\n  ===\r\nOrdering\r\n---\r\n- {NEW}\r\n"
            "  # Notes\r\n- Archive drafts.",
            f"Ordering\r\n---\r\n- {NEW}", id="underlined-subsection",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n---\n- {LITERAL}\nNotes\n---\n- Archive drafts.",
            f"- {NEW}\n---\n- {LITERAL}", id="thematic-break-after-bullet",
        ),
        pytest.param(
            f"### DONE   WHEN: ###\n- {NEW}\n  <!-- draft\n# Notes\n~~~\n-->\n"
            f"- {LITERAL}\n## Notes\n- Archive drafts.",
            f"- {NEW}\n- {LITERAL}", id="commented-boundary-and-fence",
        ),
        pytest.param(
            "# Drafts\n<!--\n## Acceptance Criteria\n- Hidden draft.\n-->",
            f"- {OLD}", id="only-commented-heading",
        ),
        pytest.param(
            f"## Done When <!-- final -->\n- {NEW}\n<!-- note --> <!-- draft\n"
            "Acceptance Criteria\n---\n- Hidden draft.\n-->",
            f"- {NEW}", id="adjacent-comments",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n- Keep `<!--` and `-->`.\n"
            "Notes <!--\n## Done When\n- Hidden draft.\n-->",
            f"- {NEW}\n- Keep `<!--` and `-->`.\nNotes ", id="inline-comment",
        ),
        pytest.param(
            f"## Done When\n- {LITERAL}<!-- draft\n## Done When\n- {OLD}\n-->\n## Notes",
            f"- {LITERAL}", id="literal-backticks-before-comment",
        ),
        pytest.param(
            f"<!-- draft \\-->\n## Done When\n- {NEW}\n## Notes",
            f"- {NEW}", id="backslash-inside-comment",
        ),
        pytest.param(
            f"Acceptance\nCriteria\n---\n- {NEW}\n\nGeneral\nNotes\n---\n- Archive drafts.",
            f"- {NEW}", id="multiline-underlined-headings",
        ),
        pytest.param(
            f"Done When\n---\n---\n- {NEW}",
            f"---\n- {NEW}", id="rule-after-underline",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n\n***\n---\n- {LITERAL}\n## Notes",
            f"- {NEW}\n\n***\n---\n- {LITERAL}", id="consecutive-rules",
        ),
        pytest.param(
            f"## Done When\n- Type <!-- to start a comment.\n- {NEW}\n## Notes",
            f"- Type <!-- to start a comment.\n- {NEW}", id="literal-opener",
        ),
        pytest.param(
            f"## Done When\n- {OLD}\n## Acceptance Criteria\n- {NEW}\n## Notes",
            f"- {NEW}", id="replacement-after-original",
        ),
        pytest.param(
            f"## Done When\n- {NEW}\n- {OLD}",
            f"- {NEW}\n- {OLD}", id="original-is-only-a-suffix",
        ),
        pytest.param(
            "# Drafts\n````markdown\n<!--\n## Done When\n```\n- Hidden draft.\n````\n"
            f"## Done When\n- {NEW}\n~~~\nNotes\n---\n~~~\n## Notes",
            f"- {NEW}\n~~~\nNotes\n---\n~~~", id="fenced-examples",
        ),
    ],
)
def test_export_uses_visible_criteria(project: _Project, briefing: str, expected: str) -> None:
    task = _export_revision(project, briefing)
    section = task.partition("## Acceptance Criteria\n\n")[2]
    assert section.partition("\n\n## Boundary Register")[0] == expected


@pytest.mark.parametrize("title", ["## Done When", "Acceptance Criteria\n---"])
def test_empty_revision_does_not_restore_interview(project: _Project, title: str) -> None:
    task = _export_revision(project, f"{title}\n<!-- draft\n- {OLD}\n-->\n## Notes\n- Archive.")
    assert "## Acceptance Criteria" not in task
    assert OLD not in task


@pytest.mark.parametrize("with_notes", [False, True])
@pytest.mark.parametrize(
    "item",
    [
        "Keep the heading:\n## Notes\n- Literal text.",
        "Keep the heading:\n## Done When\n- Literal text.",
        "Keep the heading:\nNotes\n-----\n- Literal text.",
        "Keep this comment:\n<!-- sample -->",
        "Keep this marker:\n~~~",
        "Keep trailing spaces.  ",
        "Keep a line break.\n",
        "Keep a line break.\r",
        "Keep a line break.\r\n",
        "",
    ],
)
def test_unchanged_interview_preserves_literal_markdown(
    project: _Project, item: str, with_notes: bool
) -> None:
    bullets = f"- {OLD}\n- {item}"
    notes = "\n\n## Notes\n- Archive drafts." if with_notes else ""
    task = _export_revision(project, f"## Done When\n\n{bullets}{notes}", (OLD, item))
    assert f"## Acceptance Criteria\n\n{bullets}\n\n## Boundary Register" in task


def test_backticks_survive_retraction_save_and_export(project: _Project) -> None:
    project.step("literal")
    project.step("export")
    assert _criteria() == (LITERAL,)


def test_malformed_criterion_leaves_session_readable(project: _Project) -> None:
    session = project.finish("object")
    saved = project.manager.load(session.id)
    assert saved.phase == Phase.complete
    assert saved.problem_model.acceptance_criteria == [OLD]


def test_malformed_criterion_keeps_completion_listed(project: _Project) -> None:
    session = project.finish("object")
    assert {s["id"]: s["is_complete"] for s in project.manager.list_all()} == project.saved
    listing = CliRunner().invoke(cli, ["list"])
    assert listing.exit_code == 0, listing.output
    assert session.id in listing.output
    project.step("export")


def test_malformed_criterion_does_not_revert_to_an_older_export(project: _Project) -> None:
    project.step("accept")
    project.step("replace")
    project.finish("object")
    project.step("export")
    assert _criteria() == ("Keep 5 drafts.",)


def test_repeated_exports_keep_order_and_register_bytes(project: _Project) -> None:
    for action in ("add", "duplicate", "accept", "overlap", "repeat"):
        project.step(action)
    assert _criteria() == ("List drafts in order.", "Preserve Δ.", OLD)
    assert REGISTER.read_bytes() == ("# snapshot\n" + render_boundary_register([])).encode()


def test_interrupted_revision_keeps_previous_completion(project: _Project) -> None:
    for action in ("accept", "replace", "cut", "export"):
        project.step(action)
    assert _criteria() == (OLD,)


@pytest.mark.parametrize("action", ["draft", "missing", "bad-yaml", "wrong", "interrupt"])
def test_failed_export_preserves_both_targets(project: _Project, action: str) -> None:
    project.current = {TASK.name: b"# Previous task\r\n", REGISTER.name: b"# Previous register\r\n"}
    for name, data in project.current.items():
        Path(name).write_bytes(data)
    if action != "draft":
        project.step("accept")
    if action in ("missing", "bad-yaml"):
        project.step(action)
    project.step(action if action in ("wrong", "interrupt") else "export")
    assert not ARCHIVE.exists()


def _run_sequence(
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    actions = Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
    failures = []
    trace = []
    for step, action in enumerate(actions, 1):
        trace.append(action)
        try:
            project.step(action)
        except Exception as error:
            failures.append(
                f"seed {seed} step {step} ({', '.join(trace)}): {type(error).__name__}: {error}"
            )
            if step == len(actions):
                break
            # Continue the same draws without cascading from an unreadable session.
            try:
                fresh = tmp_path / str(step)
                fresh.mkdir()
                monkeypatch.chdir(fresh)
                project = _Project()
            except Exception as restart:
                failures.append(f"Could not start a fresh project: {restart}")
                raise AssertionError("\n".join(failures)) from restart
            trace.clear()
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 10, 17, 40, 58])
def test_revised_criteria_sequences(
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    _run_sequence(project, tmp_path, monkeypatch, seed)


@pytest.mark.parametrize("error", [ValueError("bad session"), RuntimeError("save failed")])
def test_sequence_failures_report_action_prefix(
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    with patch.object(_Project, "step", side_effect=[None, error] + [None] * 48) as steps:
        with pytest.raises(AssertionError, match=r"seed 17 step 2 \(revise, export\)") as failure:
            _run_sequence(project, tmp_path, monkeypatch, 17)
    assert str(error) in str(failure.value)
    assert steps.call_count == 50


def test_failed_restart_keeps_action_trace(
    project: _Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        patch.object(_Project, "step", side_effect=[None, RuntimeError("save failed")]),
        patch.object(Path, "mkdir", side_effect=OSError("restart failed")),
        pytest.raises(AssertionError, match=r"seed 17 step 2 \(revise, export\)") as failure,
    ):
        _run_sequence(project, tmp_path, monkeypatch, 17)
    assert "save failed" in str(failure.value)
    assert "restart failed" in str(failure.value)
