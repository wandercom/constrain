"""Session lifecycle and persistence."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .models import Phase, Posture, Session
from .posture import select_posture

ALLOWED_TRANSITIONS: dict[Phase, list[Phase]] = {
    Phase.understand: [Phase.challenge],
    Phase.challenge: [Phase.synthesize],
    Phase.synthesize: [Phase.complete],
}


class SessionManager:
    """Manages session creation, persistence, and retrieval."""

    def __init__(self, base_path: str | Path) -> None:
        self.base_path = Path(base_path)
        self._sessions_dir = self.base_path / ".constrain" / "sessions"

    def create(self, posture_override: Posture | None = None) -> Session:
        posture = select_posture(posture_override)
        return Session(posture=posture)

    def save(self, session: Session) -> None:
        session.touch()
        first_time = not self._sessions_dir.exists()
        self._sessions_dir.mkdir(parents=True, exist_ok=True)

        path = self._sessions_dir / f"{session.id}.json"
        tmp = self._sessions_dir / f"{uuid4().hex}.json.tmp"
        try:
            tmp.write_text(session.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to save session: {e}") from e

        if first_time:
            self._check_gitignore()

    def load(self, session_id: str) -> Session:
        path = self._sessions_dir / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"No session found with ID '{session_id}'.")
        try:
            data = path.read_text(encoding="utf-8")
        except OSError as e:
            raise RuntimeError(f"Failed to read session file: {e}") from e
        try:
            return Session.model_validate_json(data)
        except Exception as e:
            raise ValueError(f"Session file is corrupted: {e}") from e

    def _iter_sessions(self) -> Iterator[tuple[datetime, Session]]:
        for p in self._sessions_dir.glob("*.json"):
            try:
                s = Session.model_validate_json(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            try:
                updated = datetime.fromisoformat(s.updated_at)
            except ValueError:
                # Keep sessions with opaque timestamps resumable, after dated ones.
                updated = datetime.min.replace(tzinfo=timezone.utc)
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            yield updated, s

    def find_latest_incomplete(self) -> Session | None:
        latest: Session | None = None
        latest_time: datetime | None = None
        for updated, s in self._iter_sessions():
            if s.phase == Phase.complete:
                continue
            if latest_time is None or updated > latest_time:
                latest_time = updated
                latest = s
        return latest

    def list_all(self) -> list[dict]:
        results = []
        for updated, s in self._iter_sessions():
            summary = {
                "id": s.id,
                "phase": s.phase.value,
                "posture": s.posture.value,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "understand_rounds": s.understand_rounds,
                "challenge_rounds": s.challenge_rounds,
                "is_complete": s.phase == Phase.complete,
            }
            results.append((updated, summary))
        results.sort(key=lambda item: item[0], reverse=True)
        return [summary for _, summary in results]

    def transition_phase(self, session: Session, to_phase: Phase) -> None:
        allowed = ALLOWED_TRANSITIONS.get(session.phase, [])
        if to_phase not in allowed:
            raise ValueError(
                f"Cannot transition from '{session.phase.value}' to '{to_phase.value}'."
            )
        session.phase = to_phase
        session.touch()

    def _check_gitignore(self) -> None:
        gitignore = self.base_path / ".gitignore"
        if not gitignore.exists():
            print(
                "Tip: Add '.constrain/' to your .gitignore to keep session data out of version control.",
                file=sys.stderr,
            )
            return
        try:
            content = gitignore.read_text(encoding="utf-8")
        except OSError:
            return
        for line in content.splitlines():
            stripped = line.strip()
            if stripped in (".constrain", ".constrain/", ".constrain/*"):
                return
        print(
            "Tip: Add '.constrain/' to your .gitignore to keep session data out of version control.",
            file=sys.stderr,
        )
