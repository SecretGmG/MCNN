"""Durable, bounded local collection of blind reviews and pixel drawings."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path

CLASSES = "0123456789ABCDEF"
BUDGET = 20 * 60


class CollectionStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "collection.sqlite3"
        with self.connect() as c:
            c.executescript("""CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, created REAL, spent REAL DEFAULT 0, closed INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS answers(id INTEGER PRIMARY KEY, session TEXT, task TEXT, kind TEXT, role TEXT, label TEXT, action TEXT, pixels TEXT, source_id INTEGER, pixel_hash TEXT, created REAL, UNIQUE(session,task));""")
            if "plan" not in {r[1] for r in c.execute("PRAGMA table_info(sessions)")}:
                c.execute("ALTER TABLE sessions ADD COLUMN plan TEXT DEFAULT 'draw'")

    def connect(self):
        c = sqlite3.connect(self.db, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def queue(self):
        path = self.root.parent / "review-queue.json"
        return json.loads(path.read_text()) if path.exists() else []

    def start(self, plan="draw"):
        if plan not in ("draw", "review"):
            raise ValueError("Unknown session plan")
        sid = uuid.uuid4().hex
        with self.connect() as c:
            c.execute(
                "INSERT INTO sessions(id,created,plan) VALUES (?,?,?)",
                (sid, time.time(), plan),
            )
        return self.state(sid)

    def state(self, sid):
        with self.connect() as c:
            session = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if session is None:
                raise ValueError("Unknown collection session")
            answers = c.execute(
                "SELECT * FROM answers WHERE session=? ORDER BY id", (sid,)
            ).fetchall()
        drawings = [x for x in answers if x["kind"] == "draw"]
        reviews = [x for x in answers if x["kind"] == "review"]
        done = bool(session["closed"] or session["spent"] >= BUDGET)
        task = None
        if not done:
            index = 64 if session["plan"] == "review" else len(drawings)
            if index < 64:
                # First sixteen provide a useful independent check even if the user stops early.
                round_number, c = divmod(index, 16)
                role = ("personal_check", "train", "train", "validation")[round_number]
                task = {
                    "id": f"draw-{index}",
                    "kind": "draw",
                    "label": CLASSES[(c * 7 + round_number * 3) % 16],
                    "role": role,
                    "number": index + 1,
                    "total": 64,
                }
            elif len(reviews) < min(128, len(self.queue())):
                row = self.queue()[len(reviews)]
                task = {
                    "id": row["id"],
                    "kind": "review",
                    "pixels": row["pixels"],
                    "number": len(reviews) + 1,
                    "total": min(128, len(self.queue())),
                }
            else:
                done = True
        return {
            "session": sid,
            "spent_seconds": session["spent"],
            "budget_seconds": BUDGET,
            "closed": done,
            "drawing_count": sum(x["action"] == "save" for x in drawings),
            "review_count": len(reviews),
            "task": task,
            "counts": {
                role: sum(x["action"] == "save" and x["role"] == role for x in drawings)
                for role in ("train", "validation", "personal_check")
            },
        }

    def answer(self, body):
        sid = body["session"]
        with self.connect() as c:
            if c.execute(
                "SELECT 1 FROM answers WHERE session=? AND task=?",
                (sid, body.get("task")),
            ).fetchone():
                return self.state(sid)
        state = self.state(sid)
        task = state["task"]
        if task is None:
            raise ValueError("This session is finished")
        if body.get("task") != task["id"]:
            raise ValueError("Task changed; reload the current task")
        elapsed = float(body.get("active_seconds", 0))
        if not 0 <= elapsed <= 1200:
            raise ValueError("Invalid active time")
        action = body.get("action")
        if task["kind"] == "draw":
            if action not in ("save", "skip"):
                raise ValueError("Unknown drawing action")
            pixels = body.get("pixels")
            if (
                not isinstance(pixels, list)
                or len(pixels) != 12
                or any(not isinstance(row, list) or len(row) != 12 for row in pixels)
            ):
                raise ValueError("Expected a 12 by 12 drawing")
            if any(
                type(p) not in (bool, int) or p not in (0, 1)
                for row in pixels
                for p in row
            ):
                raise ValueError("Drawing must be binary")
            if action == "save" and not any(p for row in pixels for p in row):
                raise ValueError("Draw something, or skip this prompt")
            label = task["label"]
            role = task["role"]
            source_id = None
        else:
            if action not in ("label", "ambiguous", "unreadable", "skip"):
                raise ValueError("Unknown review action")
            label = body.get("label") if action == "label" else None
            if action == "label" and (
                not isinstance(label, str) or len(label) != 1 or label not in CLASSES
            ):
                raise ValueError("Choose a hexadecimal character")
            row = next(r for r in self.queue() if r["id"] == task["id"])
            pixels = row["pixels"]
            role = "train"
            source_id = row["source_id"]
        digest = hashlib.sha256(bytes(p for row in pixels for p in row)).hexdigest()
        with self.connect() as c:
            # Recheck completion transactionally and make duplicate submissions idempotent.
            existing = c.execute(
                "SELECT 1 FROM answers WHERE session=? AND task=?", (sid, task["id"])
            ).fetchone()
            if existing:
                return self.state(sid)
            spent = c.execute(
                "SELECT spent FROM sessions WHERE id=?", (sid,)
            ).fetchone()[0]
            if spent + elapsed > BUDGET:
                c.execute(
                    "UPDATE sessions SET spent=?,closed=1 WHERE id=?", (BUDGET, sid)
                )
            else:
                c.execute(
                    "INSERT INTO answers(session,task,kind,role,label,action,pixels,source_id,pixel_hash,created) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        sid,
                        task["id"],
                        task["kind"],
                        role,
                        label,
                        action,
                        json.dumps(pixels),
                        source_id,
                        digest,
                        time.time(),
                    ),
                )
                c.execute(
                    "UPDATE sessions SET spent=spent+? WHERE id=?", (elapsed, sid)
                )
        return self.state(sid)

    def finish(self, sid, elapsed=0):
        elapsed = float(elapsed)
        if not 0 <= elapsed <= 1200:
            raise ValueError("Invalid active time")
        state = self.state(sid)
        if state["closed"]:
            return state
        with self.connect() as c:
            c.execute(
                "UPDATE sessions SET spent=MIN(?,spent+?),closed=1 WHERE id=?",
                (BUDGET, elapsed, sid),
            )
        return self.state(sid)

    def export(self):
        with self.connect() as c:
            rows = [dict(x) for x in c.execute("SELECT * FROM answers ORDER BY id")]
        for row in rows:
            row["pixels"] = json.loads(row["pixels"])
        return {
            "format": "mcnn.pixel_collection.v1",
            "shape": [12, 12],
            "answers": rows,
            "protocol": "personal_check drawings never enter training; ambiguous/unreadable review items are quarantined",
        }
