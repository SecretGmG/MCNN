"""Durable collection of grid drawings and blind reviews."""

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path

CLASSES = "0123456789ABCDEF"


def pixel_hash(pixels):
    return hashlib.sha256(bytes(p for row in pixels for p in row)).hexdigest()


def validate_pixels(pixels):
    if (
        not isinstance(pixels, list)
        or len(pixels) != 12
        or any(not isinstance(row, list) or len(row) != 12 for row in pixels)
        or any(type(p) not in (bool, int) or p not in (0, 1) for row in pixels for p in row)
        or not any(p for row in pixels for p in row)
    ):
        raise ValueError("Draw on a 12×12 binary grid before saving")


class CollectionStore:
    def __init__(self, root, reviews=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "collection.sqlite3"
        self.reviews = reviews or self.saved_queue
        with self.connect() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY, created REAL
                );
                CREATE TABLE IF NOT EXISTS answers(
                    id INTEGER PRIMARY KEY, session TEXT, task TEXT, kind TEXT,
                    role TEXT, label TEXT, action TEXT, pixels TEXT, source_id INTEGER,
                    pixel_hash TEXT, created REAL, UNIQUE(session,task)
                );
                CREATE INDEX IF NOT EXISTS answers_review
                    ON answers(kind, task, pixel_hash);
            """)

    def connect(self):
        conn = sqlite3.connect(self.db, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def saved_queue(self, source):
        path = self.root.parent / "review-queue.json"
        return json.loads(path.read_text()) if path.is_file() else ()

    def start(self, mode="draw", source="model"):
        with self.connect() as c:
            sid = uuid.uuid4().hex
            c.execute("INSERT INTO sessions(id,created) VALUES (?,?)", (sid, time.time()))
            return self._state(c, sid, mode, source)

    def state(self, sid, mode="draw", source="model"):
        with self.connect() as c:
            return self._state(c, sid, mode, source)

    def _state(self, conn, sid, mode, source):
        if mode not in ("draw", "review") or source not in ("model", "oracle"):
            raise ValueError("Unknown collection mode or review source")
        if conn.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone() is None:
            raise ValueError("Unknown collection session")
        counts = {
            row["kind"]: row["count"]
            for row in conn.execute(
                "SELECT kind, count(*) AS count FROM answers WHERE action != 'skip' GROUP BY kind"
            )
        }
        task = None
        if mode == "draw":
            number = conn.execute(
                """SELECT count(DISTINCT substr(task, 1, instr(task, ':') - 1))
                   FROM answers WHERE session=? AND kind='draw' AND task LIKE 'grid-%:%'""",
                (sid,),
            ).fetchone()[0]
            cycle, index = divmod(number, len(CLASSES))
            task = {
                "id": f"grid-{number}",
                "kind": "draw",
                "label": CLASSES[index * 7 % len(CLASSES)],
                "role": "validation" if (cycle + index) % 5 == 4 else "train",
            }
        else:
            reviewed = conn.execute(
                """SELECT task, pixel_hash FROM answers
                   WHERE kind='review' OR (action='save' AND role IN ('validation','personal_check'))"""
            ).fetchall()
            ids = {row["task"] for row in reviewed}
            hashes = {row["pixel_hash"] for row in reviewed}
            for row in self.reviews(source):
                if row["id"] not in ids and (row.get("pixel_hash") or pixel_hash(row["pixels"])) not in hashes:
                    task = {"id": row["id"], "kind": "review", "pixels": row["pixels"]}
                    break
        return {
            "session": sid, "mode": mode, "source": source, "task": task,
            "drawing_count": counts.get("draw", 0), "review_count": counts.get("review", 0),
        }

    def answer(self, body):
        sid, task_id, action = (body[key] for key in ("session", "task", "action"))
        mode, source = body.get("mode", "draw"), body.get("source", "model")
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute(
                "SELECT 1 FROM answers WHERE session=? AND task IN (?,?,?,?)",
                (sid, task_id, f"{task_id}:1", f"{task_id}:2", f"{task_id}:skip"),
            ).fetchone():
                return self._state(conn, sid, mode, source)
            state = self._state(conn, sid, mode, source)
            task = state["task"]
            if not task or task["id"] != task_id:
                raise ValueError("This prompt changed. Reload the current example.")
            role, label, source_id = "train", None, None
            if mode == "draw":
                role, label = task["role"], task["label"]
                if action == "save":
                    drawings = body.get("drawings")
                    if not isinstance(drawings, dict) or not drawings or not drawings.keys() <= {"1", "2"}:
                        raise ValueError("Select one or both drawing widths")
                    for pixels in drawings.values():
                        validate_pixels(pixels)
                elif action == "skip":
                    drawings = {"skip": []}
                else:
                    raise ValueError("Unknown drawing action")
                rows = [(f"{task_id}:{width}", pixels) for width, pixels in drawings.items()]
            else:
                if action not in ("label", "ambiguous", "unreadable", "skip"):
                    raise ValueError("Unknown review action")
                if action == "label":
                    label = body.get("label")
                    if not isinstance(label, str) or len(label) != 1 or label not in CLASSES:
                        raise ValueError("Choose a hexadecimal character")
                item = next(row for row in self.reviews(source) if row["id"] == task_id)
                source_id = item.get("source_id")
                rows = [(task_id, item["pixels"])]
            conn.executemany(
                """INSERT INTO answers(
                    session,task,kind,role,label,action,pixels,source_id,pixel_hash,created
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [
                    (sid, key, mode, role, label, action, json.dumps(pixels),
                     source_id, pixel_hash(pixels), time.time())
                    for key, pixels in rows
                ],
            )
            return self._state(conn, sid, mode, source)

    def export(self):
        with self.connect() as conn:
            rows = [dict(row) for row in conn.execute("SELECT * FROM answers ORDER BY id")]
        for row in rows:
            row["pixels"] = json.loads(row["pixels"])
        return {"format": "mcnn.pixel_collection.v1", "shape": [12, 12], "answers": rows}
