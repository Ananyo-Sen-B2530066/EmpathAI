import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from rich.console import Console

console = Console(markup=False, highlight=False)
ROOT = Path("reports/terminal_tests")


def yes(prompt):
    return input(prompt+" [y/N] ").strip().lower() in ("y", "yes")


def elapsed(start):
    return round((perf_counter()-start)*1000, 1)


class Report:
    def __init__(self, category):
        self.id = uuid4().hex[:12]
        self.start = perf_counter()
        self.path = ROOT/category/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+self.id)
        self.events = []
        self.lock = Lock()
        self.event("SESSION", "Started", session=self.id)

    def event(self, module, message, *, private=None, **fields):
        # Free-form conversation and partial captions may be displayed without persisting them.
        with self.lock:
            at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            self.events.append(dict(at=at, module=module, message=message, **fields))
            console.print(f"{at[11:23]} [{module}] {message}", fields or "", private or "")

    def save(self, status):
        self.event("SESSION", "Finished", status=status, duration_ms=elapsed(self.start))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(session=self.id, status=status, events=self.events)
        self.path.with_suffix(".json").write_text(json.dumps(data, indent=2)+"\n")
        lines = [f"# {self.path.parent.name} · {self.id}", "", f"Result: **{status}**", ""]
        for event in self.events:
            details = {k:v for k,v in event.items() if k not in ("at","module","message")}
            lines.append(f"- {event['at']} **{event['module']}**: {event['message']} {json.dumps(details,ensure_ascii=False)}")
        self.path.with_suffix(".md").write_text("\n".join(lines)+"\n")
        console.print("Report:", str(self.path.with_suffix(".md")))
