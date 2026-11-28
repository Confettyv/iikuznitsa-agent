import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ManagerInbox:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()

    def _read(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def answers(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.with_name("answers.json").read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def save_answer(self, ticket: dict[str, Any], answer: str) -> None:
        asked = [m["text"] for m in ticket.get("messages", []) if m.get("role") == "customer"]
        if not asked:
            return
        with self.lock:
            rows = [*self.answers(), {"q": asked[-1], "a": answer, "at": self._now()}]
            path = self.path.with_name("answers.json")
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self._read()
            # Older open requests have never been joined by a manager; active or closed
            # requests have already been handled.
            for row in rows:
                row.setdefault("opened", row.get("status") != "open")
            return sorted(rows, key=lambda row: row.get("created_at", ""), reverse=True)

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("sid", ""))[:64]
        name = str(payload.get("name", "")).strip()[:120]
        email = str(payload.get("email", "")).strip()[:200]
        phone = str(payload.get("phone", "")).strip()[:80]
        summary = str(payload.get("summary", "")).strip()[:2000]
        auto_proposal = bool(payload.get("auto_proposal"))
        if not sid or (not auto_proposal and (not name or not (email or phone))):
            raise ValueError("sid, name, and email or phone are required")
        if auto_proposal and not name:
            name = "Посетитель сайта"
        transcript = payload.get("transcript", [])
        if not isinstance(transcript, list):
            transcript = []
        messages = [
            {
                "role": str(item.get("role", "customer"))[:20],
                "text": str(item.get("text", ""))[:2000],
                "at": item.get("at") or self._now(),
            }
            for item in transcript[-80:]
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]
        ticket = {
            "id": uuid.uuid4().hex,
            "sid": sid,
            "status": "open",
            "opened": False,
            "created_at": self._now(),
            "updated_at": self._now(),
            "customer": {"name": name, "email": email, "phone": phone},
            "summary": summary,
            "source": "proposal" if auto_proposal else "customer",
            "selected_offer": payload.get("selected_offer"),
            "proposal": payload.get("proposal"),
            "messages": messages,
        }
        with self.lock:
            rows = self._read()
            rows.append(ticket)
            self._write(rows)
        return ticket

    def by_id(self, ticket_id: str) -> dict[str, Any] | None:
        with self.lock:
            return next((row for row in self._read() if row.get("id") == ticket_id), None)

    def by_sid(self, sid: str) -> dict[str, Any] | None:
        with self.lock:
            return next(
                (
                    row
                    for row in reversed(self._read())
                    if row.get("sid") == sid and row.get("status") != "closed"
                ),
                None,
            )

    def add_message(self, ticket_id: str, role: str, text: str) -> dict[str, Any] | None:
        with self.lock:
            rows = self._read()
            ticket = next((row for row in rows if row.get("id") == ticket_id), None)
            if ticket is None:
                return None
            ticket.setdefault("messages", []).append(
                {"role": role, "text": text[:2000], "at": self._now()}
            )
            ticket["updated_at"] = self._now()
            if role == "manager":
                ticket["status"] = "active"
                ticket["opened"] = True
            self._write(rows)
            return ticket

    def set_status(self, ticket_id: str, status: str) -> dict[str, Any] | None:
        with self.lock:
            rows = self._read()
            ticket = next((row for row in rows if row.get("id") == ticket_id), None)
            if ticket is None:
                return None
            ticket["status"] = status
            if status in {"active", "closed"}:
                ticket["opened"] = True
            ticket["updated_at"] = self._now()
            self._write(rows)
            return ticket

    def update_context(
        self, ticket_id: str, selected_offer: dict[str, Any] | None, proposal: dict[str, Any] | None
    ) -> None:
        with self.lock:
            rows = self._read()
            ticket = next((row for row in rows if row.get("id") == ticket_id), None)
            if ticket is None:
                return
            if selected_offer is not None:
                ticket["selected_offer"] = selected_offer
            if proposal is not None:
                ticket["proposal"] = proposal
            ticket["updated_at"] = self._now()
            self._write(rows)

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat(timespec="microseconds")
