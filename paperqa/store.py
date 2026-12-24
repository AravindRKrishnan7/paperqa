"""Stored documents: one SQLite file with keyword search (FTS5) and embeddings."""
import hashlib
import re
import sqlite3
from pathlib import Path

import numpy as np

from . import PipelineError
from .extract import LOW_CONFIDENCE, SUPPORTED, extract

CHUNK_WORDS, OVERLAP = 180, 40
QUERY_PREFIX = "Instruct: Given an exam question, retrieve passages that answer it\nQuery: "
STOP = set("a an and are as at be by do does for from give how in is it its of on or that the to what when where "
           "which who why with write explain describe define list state discuss briefly short note notes marks any "
           "following between suitable example examples neat diagram mention compare differentiate".split())


def words(text):
    return re.findall(r"[^\W_]+(?:[\u0300-\u036f\u0900-\u0dff\u200c\u200d]+[^\W_]*)*", text.lower())


def chunks(text):
    w = text.split()
    for i in range(0, max(len(w) - OVERLAP, 1), CHUNK_WORDS - OVERLAP):
        part = " ".join(w[i:i + CHUNK_WORDS])
        if part:
            yield part


class Store:
    def __init__(self, path, client=None):
        self.client = client          # None = keyword search only
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS docs(name TEXT PRIMARY KEY, sha TEXT);
            CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc TEXT, page INT, text TEXT, vec BLOB);
            CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
                text, tokenize="porter unicode61 categories 'L* N* M* Co'");""")

    def _mode(self):
        return self.client.embed_model if self.client else "keywords-only"

    def _drop(self, name):
        self.db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE doc=?)", (name,))
        self.db.execute("DELETE FROM chunks WHERE doc=?", (name,))
        self.db.execute("DELETE FROM docs WHERE name=?", (name,))

    def sync(self, folder, lang="eng", log=print):
        """Make the index match the folder. Unchanged files are skipped. Returns failures."""
        folder = Path(folder)
        if not folder.is_dir():
            raise PipelineError(f"documents folder not found: {folder}")
        old = self.db.execute("SELECT value FROM meta WHERE key='mode'").fetchone()
        settings = f"{self._mode()}|{lang}|{CHUNK_WORDS}"
        if old and old[0] != settings:
            log("Settings changed, rebuilding the index")
            self.db.executescript("DELETE FROM fts; DELETE FROM chunks; DELETE FROM docs;")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES('mode', ?)", (settings,))
        have = dict(self.db.execute("SELECT name, sha FROM docs"))
        files = {str(p.relative_to(folder)): p for p in sorted(folder.rglob("*"))
                 if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED}
        for name in have.keys() - files.keys():
            self._drop(name)
            log(f"  removed  {name}")
        failures = []
        for name, path in files.items():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if have.get(name) == sha:
                log(f"  same     {name}")
                continue
            try:
                pages = extract(path, lang)
                rows = [(p.number, c) for p in pages for c in chunks(p.text)]
                if not rows:
                    raise PipelineError("no readable text")
            except PipelineError as e:
                failures.append(f"{name}: {e}")
                log(f"  FAILED   {name}: {e}")
                continue
            vecs = [None] * len(rows)
            if self.client:
                m = np.array(self.client.embed([t for _, t in rows]), dtype=np.float32)
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
                vecs = [v.tobytes() for v in m]
            with self.db:
                self._drop(name)
                for (page, text), v in zip(rows, vecs):
                    cur = self.db.execute("INSERT INTO chunks(doc,page,text,vec) VALUES(?,?,?,?)", (name, page, text, v))
                    self.db.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (cur.lastrowid, text))
                self.db.execute("INSERT INTO docs VALUES(?,?)", (name, sha))
            log(f"  indexed  {name} ({len(pages)} page(s), {len(rows)} passage(s))")
            weak = [p.number for p in pages if p.confidence is not None and p.confidence < LOW_CONFIDENCE]
            if weak:
                log(f"           low OCR confidence on page(s) {weak}; answers from them may be wrong")
        self.db.commit()
        return failures

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def require_ready(self):
        mode = self.db.execute("SELECT value FROM meta WHERE key='mode'").fetchone()
        if not mode or not self.count():
            raise PipelineError("no documents indexed yet. Run the index command first")
        if mode[0].split("|")[0] != self._mode():
            raise PipelineError(f"the index was built with {mode[0].split('|')[0]}; run index again with this setting")

    def search(self, query, k=5):
        """Merge keyword and embedding rankings (reciprocal rank fusion)."""
        self.require_ready()
        scores = {}
        terms = list(dict.fromkeys(w for w in words(query) if w not in STOP))
        if terms:
            match = " OR ".join(f'"{t}"' for t in terms)
            for r, (i,) in enumerate(self.db.execute(
                    "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY rank LIMIT 20", (match,))):
                scores[i] = scores.get(i, 0) + 1 / (60 + r)
        if self.client:
            rows = self.db.execute("SELECT id, vec FROM chunks").fetchall()
            m = np.frombuffer(b"".join(v for _, v in rows), dtype=np.float32).reshape(len(rows), -1)
            q = np.array(self.client.embed([QUERY_PREFIX + query])[0], dtype=np.float32)
            for r, j in enumerate(np.argsort(-(m @ q))[:20]):
                scores[rows[j][0]] = scores.get(rows[j][0], 0) + 1 / (60 + r)
        top = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [dict(zip(("doc", "page", "text"),
                         self.db.execute("SELECT doc,page,text FROM chunks WHERE id=?", (i,)).fetchone())) for i in top]
