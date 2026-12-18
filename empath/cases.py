"""One optimistic revision per atomic conversation update, including any ticket."""
import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4


class Conflict(ValueError):
    pass


class CaseStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("EMPATH_DB", "outputs/care.sqlite"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS cases(
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, revision INTEGER NOT NULL,
                content TEXT NOT NULL, updated TEXT DEFAULT CURRENT_TIMESTAMP)""")
            con.execute("""CREATE TABLE IF NOT EXISTS voice_analysis(
                case_id TEXT PRIMARY KEY, message_count INTEGER NOT NULL, result TEXT NOT NULL)""")

    @staticmethod
    def _read(row):
        case = json.loads(row[0])
        if row[1] and row[1] >= case.get("analyzed_messages", 0):
            case.update(json.loads(row[2]))
        return case

    def save_analysis(self, case_id, count, result):
        # Independent of conversation revisions: slow inference can never undo
        # a newer message, human takeover, ticket or closed state.
        with sqlite3.connect(self.path) as con:
            con.execute("""INSERT INTO voice_analysis VALUES(?,?,?) ON CONFLICT(case_id)
                DO UPDATE SET message_count=excluded.message_count, result=excluded.result
                WHERE excluded.message_count >= voice_analysis.message_count""",
                        (case_id, count, json.dumps(result)))

    def create(self, owner):
        case = dict(id=uuid4().hex, revision=0, status="open", messages=[], rows=[], events=[],
                    issue=None, steps=[], failures=0, offered=False, ticket=None, recommendation="",
                    emotion_state={}, emotion_history=[])
        with sqlite3.connect(self.path) as con:
            con.execute("INSERT INTO cases(id,owner,revision,content) VALUES(?,?,0,?)",
                        (case["id"], owner, json.dumps(case)))
        return case

    def list(self, owner=None):
        sql = "SELECT content,message_count,result FROM cases LEFT JOIN voice_analysis ON id=case_id"
        params = ()
        if owner is not None:
            sql, params = sql + " WHERE owner=?", (owner,)
        with sqlite3.connect(self.path) as con:
            return [self._read(r) for r in con.execute(sql+" ORDER BY updated DESC,cases.rowid DESC", params)]

    def get(self, case_id, owner):
        with sqlite3.connect(self.path) as con:
            row = con.execute("""SELECT content,message_count,result FROM cases
                LEFT JOIN voice_analysis ON id=case_id WHERE id=? AND owner=?""", (case_id, owner)).fetchone()
        if not row:
            raise ValueError("Conversation unavailable.")
        return self._read(row)

    def status(self, case_id, owner):
        with sqlite3.connect(self.path) as con:
            row = con.execute("SELECT json_extract(content,'$.status') FROM cases WHERE id=? AND owner=?",
                              (case_id, owner)).fetchone()
        if not row:
            raise ValueError("Conversation unavailable.")
        return row[0]

    def save(self, case):
        updated = {**case, "revision": case["revision"]+1}
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for msg in updated["messages"]:
            msg.setdefault("at", now)
        with sqlite3.connect(self.path) as con:
            changed = con.execute("""UPDATE cases SET content=?, revision=?, updated=CURRENT_TIMESTAMP
                WHERE id=? AND revision=?""", (json.dumps(updated), updated["revision"], case["id"], case["revision"]))
            if not changed.rowcount:
                raise Conflict("The conversation changed. Refresh to read the latest messages before sending.")
        return updated

    def agent(self, case, action, text=""):
        case = dict(case)
        if action == "take" and case["status"] in ("open", "waiting"):
            case["status"] = "agent"
            message = "A support representative has joined this conversation."
        elif action == "reply" and case["status"] == "agent" and text.strip():
            message = text.strip()
        elif action == "close" and case["status"] == "agent":
            case["status"] = "resolved"
            message = "The representative marked this conversation complete."
        else:
            raise ValueError("This action is unavailable for the current case status.")
        case["messages"] = [*case["messages"], dict(role="representative", text=message)]
        return self.save(case)
