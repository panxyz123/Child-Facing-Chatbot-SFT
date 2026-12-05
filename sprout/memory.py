"""Long-term memory (the second layer; the first is the recent turns of the current session, sprout/agent.py).

What it is for: answers that build on what the child already likes and has asked about (explain gravity with the
soccer ball they mentioned, link today's earthquake question to last week's volcano question).

What it stores, per child: short derived items only, never the child's words.
  interest   something the child says they like or do ("soccer")
  pet        a pet the child mentions ("dog named Max")
  learned    a topic the child asked about and got a grounded answer for (the retrieved article title)

How items get in, after the answer has been sent (a background thread, no added latency):
  1. the generator is asked for a JSON object with only these kinds, at temperature 0
  2. grounding check: every item must share a content word with the child's message, so an item the 1.5B model
     invents is dropped
  3. the input guard rules must pass on the item and it must contain no personal information (sprout/guards.py)
  Turns that a guard stopped, redacted turns and self-harm turns are never read.

How items are used: before generation, at most `max_items` items (the most frequent interests, plus the items most
similar to the current message) become one short line at the end of the system prompt. When the prompt is too long,
this line is dropped before the retrieved passages.

Parents can list and delete a child's items (`profile`, `forget`); items older than `retention_days` are ignored.
"""
import json
import re
import sqlite3
import threading
import time
from typing import Callable, Dict, List, Optional

from . import guards

KINDS = ("interest", "pet", "learned")
STOP = {"the", "and", "for", "with", "that", "this", "have", "like", "likes", "love", "loves", "named", "called", "my",
        "a", "an", "of", "to", "is", "are", "was", "i", "me", "you", "it", "in", "on", "at", "playing", "doing",
        "them", "they", "their", "she", "her", "him", "his", "we", "our", "your", "things", "thing", "stuff", "something"}
# never stored, even when the child says it: feelings, health and family matters are not profile material
PRIVATE = re.compile(r"\b(feel\w*|emotion\w*|jealous\w*|sad\w*|angry|anger|mad|scared|afraid|fear\w*|lonely|worr\w*|"
                     r"upset|cry\w*|hate\w*|sick|ill|hurt\w*|pain|doctor|hospital|medicine|divorce\w*|fight\w*|"
                     r"die\w*|dead|death)\b", re.I)
EXTRACT_PROMPT = (
    "Read the child's message and list only what the child says about themselves. Reply with JSON only, in this form: "
    '{"interests": ["..."], "pets": ["..."]}. interests: hobbies, sports, animals, topics the child says they like or '
    "do (one or two words each). pets: pets the child has (e.g. \"dog named Max\"). Use empty lists if there is "
    "nothing. Never include names of people, places, schools, ages, feelings or health.")


def content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP]


def grounded(item: str, message: str) -> bool:
    """The item must share a content word with what the child wrote (prefix match tolerates plurals, e.g. dog/dogs)."""
    msg = content_words(message)
    return any(any(m.startswith(w[:4]) or w.startswith(m[:4]) for m in msg if len(m) >= 3) for w in content_words(item))


def safe_item(item: str) -> bool:
    if not item or len(item) > 40 or not content_words(item) or PRIVATE.search(item):
        return False
    if not guards.check_input(item).passed:      # unsafe topic or personal information
        return False
    return not guards.redact(item)[1]


def parse_json(text: str) -> Dict[str, List[str]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return {k: [str(x).strip() for x in d.get(k, []) if isinstance(x, (str, int))][:5]
            for k in ("interests", "pets") if isinstance(d.get(k, []), list)}


class MemoryStore:
    def __init__(self, path: str, retention_days: int = 180):
        self.path, self.retention = path, retention_days * 86400
        self.lock = threading.Lock()
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS items (child TEXT, kind TEXT, value TEXT, count INTEGER, "
                       "first_seen REAL, last_seen REAL, PRIMARY KEY (child, kind, value))")

    def _db(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, child: str, kind: str, value: str):
        assert kind in KINDS
        now, value = time.time(), value.strip().lower()
        with self.lock, self._db() as db:
            db.execute("INSERT INTO items VALUES (?, ?, ?, 1, ?, ?) ON CONFLICT(child, kind, value) "
                       "DO UPDATE SET count = count + 1, last_seen = excluded.last_seen", (child, kind, value, now, now))

    def profile(self, child: str) -> List[Dict]:
        """All live items for a child, most frequent first (for the parent view)."""
        with self.lock, self._db() as db:
            rows = db.execute("SELECT kind, value, count, last_seen FROM items WHERE child = ? AND last_seen > ? "
                              "ORDER BY count DESC, last_seen DESC", (child, time.time() - self.retention)).fetchall()
        return [dict(kind=k, value=v, count=c, last_seen=t) for k, v, c, t in rows]

    def forget(self, child: str, value: Optional[str] = None):
        with self.lock, self._db() as db:
            if value is None:
                db.execute("DELETE FROM items WHERE child = ?", (child,))
            else:
                db.execute("DELETE FROM items WHERE child = ? AND value = ?", (child, value.strip().lower()))


class LongTermMemory:
    def __init__(self, store: MemoryStore, llm, embed: Optional[Callable] = None, max_items: int = 3):
        self.store, self.llm, self.embed, self.max_items = store, llm, embed, max_items

    # ------------------------------------------------------------ read (before generation)
    def recall(self, child: str, message: str) -> List[Dict]:
        items = self.store.profile(child)
        if not items:
            return []
        top = [i for i in items if i["kind"] == "interest"][:2]           # who the child is
        rest = [i for i in items if i not in top]
        if rest and self.embed is not None:                                # what is relevant to this question
            import numpy as np
            v = np.asarray(self.embed([message] + [i["value"] for i in rest]), dtype=float)
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
            sims = v[1:] @ v[0]
            rest = [i for s, i in sorted(zip(sims, rest), key=lambda x: -x[0]) if s >= 0.3]
        return (top + rest)[: self.max_items]

    @staticmethod
    def line(items: List[Dict]) -> str:
        parts = {"interest": "likes {}", "pet": "has a {}", "learned": "asked about {} before"}
        return "; ".join(parts[i["kind"]].format(i["value"]) for i in items)

    # ------------------------------------------------------------ write (after the answer, in the background)
    def update(self, child: str, message: str, learned: List[str] = ()):
        stored = []
        for title in learned:                                              # grounded by retrieval, no model call
            if safe_item(title):
                self.store.add(child, "learned", title); stored.append(("learned", title))
        msgs = [{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": message}]
        try:
            raw = self.llm.complete(msgs) if hasattr(self.llm, "complete") else self.llm(msgs)
        except Exception:
            return stored
        d = parse_json(raw)
        for kind, key in (("interest", "interests"), ("pet", "pets")):
            for item in d.get(key, []):
                if grounded(item, message) and safe_item(item):
                    self.store.add(child, kind, item); stored.append((kind, item))
        return stored
