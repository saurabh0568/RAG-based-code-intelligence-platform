"""RAG engine: clone -> AST chunk -> git history -> embed -> store -> hybrid retrieve.

Mirrors the reference notebook while being robust: every heavy dependency
(tree-sitter, sentence-transformers) has a working fallback so the site still runs.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from . import config

# ----------------------------------------------------------------------------
# Optional tree-sitter
# ----------------------------------------------------------------------------
try:  # pragma: no cover - import guard
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language

    _TS_AVAILABLE = True
    _TS_ERROR = None
except Exception as exc:  # pragma: no cover
    Parser = None  # type: ignore
    get_language = None  # type: ignore
    _TS_AVAILABLE = False
    _TS_ERROR = str(exc)


# ----------------------------------------------------------------------------
# Embeddings (sentence-transformers with deterministic fallback)
# ----------------------------------------------------------------------------
class _HashEmbedder:
    """Deterministic hashing embedding used when sentence-transformers is absent."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: List[str], **_: object) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=float)
        for i, text in enumerate(texts):
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]+|[^\s]", (text or "").lower())
            if not toks:
                toks = ["<empty>"]
            for tok in toks[:512]:
                h = hash(tok)
                out[i, h % self.dim] += 1.0 if ((h >> 1) & 1) == 0 else -1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class Embedder:
    _lock = threading.Lock()
    _instance: Optional["Embedder"] = None

    def __init__(self) -> None:
        self.model = None
        self.name = config.EMBED_MODEL_NAME
        self.backend = "unknown"
        try:  # pragma: no cover - depends on environment
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(config.EMBED_MODEL_NAME)
            self.backend = "sentence-transformers"
        except Exception as exc:  # pragma: no cover
            self.model = _HashEmbedder(384)
            self.backend = f"hash-fallback ({str(exc)[:100]})"

    @classmethod
    def get(cls) -> "Embedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=float)
        vecs = self.model.encode(texts, batch_size=32, show_progress_bar=False,
                                 normalize_embeddings=False)
        return np.asarray(vecs, dtype=float)


def embedder_info() -> Dict[str, str]:
    """Report embedding config without importing/loading the (slow) torch stack."""
    import importlib.util

    if importlib.util.find_spec("sentence_transformers") is not None:
        backend = "sentence-transformers (loads on first index)"
    else:  # pragma: no cover
        backend = "hash-fallback"
    return {"model": config.EMBED_MODEL_NAME, "backend": backend}


# ----------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------
@dataclass
class Chunk:
    repo: str
    file_path: str
    ext: str
    language: str
    node_type: str
    name: str
    start_line: int
    end_line: int
    code: str
    commits: List[Dict] = field(default_factory=list)
    history_text: str = ""
    code_embedding: List[float] = field(default_factory=list)
    history_embedding: List[float] = field(default_factory=list)

    def chunk_id(self) -> str:
        return f"{self.repo}::{self.file_path}::{self.name}::{self.start_line}-{self.end_line}"


# ----------------------------------------------------------------------------
# Repo helpers
# ----------------------------------------------------------------------------
def repo_name_from_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    name = cleaned.split("/")[-1].split(":")[-1]
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", name).strip("-") or "repo"
    return name


def _run_git(args: List[str], cwd: Path, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="ignore", timeout=timeout,
    )


def clone_repo(url: str, dest: Path, depth: int) -> None:
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
        if dest.exists():
            subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(dest)], check=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone"]
    if depth and depth > 0:
        cmd += ["--depth", str(depth)]
    cmd += [url, str(dest)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "git clone failed")[:500])


def read_commits(repo_dir: Path, limit: int = 40) -> List[Dict]:
    try:
        out = _run_git(
            ["log", f"--max-count={limit}", "--pretty=format:%h%x1f%an%x1f%ad%x1f%s", "--date=short"],
            cwd=repo_dir,
        ).stdout
    except Exception:
        return []
    commits = []
    for line in out.splitlines():
        parts = line.split("\x1f")
        if len(parts) == 4:
            commits.append({"hash": parts[0], "author": parts[1], "date": parts[2], "message": parts[3]})
    return commits


def current_branch(repo_dir: Path) -> str:
    try:
        return _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir).stdout.strip() or "main"
    except Exception:
        return "main"


def list_source_files(repo_dir: Path) -> List[Path]:
    files: List[Path] = []
    for p in repo_dir.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel_parts = set(p.relative_to(repo_dir).parts)
        except ValueError:
            continue
        if rel_parts & config.EXCLUDE_DIRS:
            continue
        if p.suffix.lower() in config.LANG_BY_EXT:
            files.append(p)
    return sorted(files)


def select_files(repo_dir: Path, limit: int) -> List[Path]:
    files = list_source_files(repo_dir)
    by_ext: Dict[str, List[Path]] = {}
    for f in files:
        by_ext.setdefault(f.suffix.lower(), []).append(f)
    selected: List[Path] = []
    per_ext = max(1, limit // max(1, len(by_ext)))
    for lst in by_ext.values():
        selected.extend(lst[:per_ext])
    if len(selected) < limit:
        chosen = set(selected)
        for f in files:
            if f not in chosen:
                selected.append(f)
                if len(selected) >= limit:
                    break
    return sorted(set(selected))[:limit]


# ----------------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------------
def _node_name(node, source_bytes: bytes) -> str:
    for field_name in config.NAME_FIELD_CANDIDATES:
        child = node.child_by_field_name(field_name)
        if child is not None:
            txt = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()
            if txt:
                return txt.split("(")[0].strip().split(".")[-1]
    for child in node.children:
        if "identifier" in child.type or child.type in ("name", "type_identifier", "field_identifier"):
            txt = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()
            if txt:
                return txt
    return f"<anon@{node.start_point[0] + 1}>"


def _chunk_ok(line_count: int, code_len: int) -> bool:
    return 2 <= line_count <= 260 and code_len <= 12000


def _extract_ts(repo: str, repo_dir: Path, file_path: Path, rel: str) -> List[Chunk]:
    ext = file_path.suffix.lower()
    ts_lang, lang_label = config.LANG_BY_EXT[ext]
    language = get_language(ts_lang)
    parser = Parser(language)
    source = file_path.read_text(encoding="utf-8", errors="ignore")
    src_bytes = source.encode("utf-8", errors="ignore")
    tree = parser.parse(src_bytes)
    if tree is None:
        return []

    out: List[Chunk] = []

    def walk(node, depth: int = 0) -> None:
        if node.type in config.CHUNK_NODE_TYPES:
            name = _node_name(node, src_bytes)
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = src_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
            if _chunk_ok(end - start + 1, len(code)):
                out.append(Chunk(repo=repo, file_path=rel, ext=ext, language=lang_label,
                                 node_type=node.type, name=name, start_line=start,
                                 end_line=end, code=code))
        if depth > 2 and node.type in config.CHUNK_NODE_TYPES:
            return
        for ch in node.children:
            walk(ch, depth + 1)

    walk(tree.root_node)

    seen = set()
    deduped: List[Chunk] = []
    for c in out:
        key = (c.name, c.start_line, c.end_line, c.node_type)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    return deduped


_PY_DEF = re.compile(r"^(?P<indent>\s*)(?:async\s+)?(?:def|class)\s+(?P<name>[A-Za-z_]\w*)")
_BRACE_DEF = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+|static\s+|async\s+)*"
    r"(?:function\s+(?P<fname>[A-Za-z_$][\w$]*)|func\s+(?:\([^)]*\)\s*)?(?P<gname>[A-Za-z_]\w*)"
    r"|class\s+(?P<cname>[A-Za-z_$][\w$]*)|(?P<mname>[A-Za-z_$][\w$]*)\s*\([^;]*\)\s*(?::[^{]+)?\{)"
)


def _fallback_chunks(repo: str, file_path: Path, rel: str) -> List[Chunk]:
    ext = file_path.suffix.lower()
    _, lang_label = config.LANG_BY_EXT[ext]
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    chunks: List[Chunk] = []

    if lang_label == "Python":
        starts = []
        for i, line in enumerate(lines):
            m = _PY_DEF.match(line)
            if m:
                starts.append((i, len(m.group("indent")), m.group("name")))
        for idx, (start, indent, name) in enumerate(starts):
            end = len(lines) - 1
            for nxt, nindent, _ in starts[idx + 1:]:
                if nindent <= indent:
                    end = nxt - 1
                    break
            code = "\n".join(lines[start:end + 1])
            if _chunk_ok(end - start + 1, len(code)):
                chunks.append(Chunk(repo, rel, ext, lang_label, "function_definition",
                                    name, start + 1, end + 1, code))
        return chunks

    # Brace-oriented fallback (JS/TS/Go/Java/Rust/C-family/...)
    for i, line in enumerate(lines):
        m = _BRACE_DEF.match(line)
        if not m:
            continue
        name = m.group("fname") or m.group("gname") or m.group("cname") or m.group("mname") or "<anon>"
        brace_at = None
        for j in range(i, min(i + 8, len(lines))):
            if "{" in lines[j]:
                brace_at = j
                break
        if brace_at is None:
            continue
        depth = 0
        end = None
        for j in range(brace_at, len(lines)):
            depth += lines[j].count("{") - lines[j].count("}")
            if depth <= 0 and j >= brace_at:
                end = j
                break
        if end is None:
            continue
        code = "\n".join(lines[i:end + 1])
        if _chunk_ok(end - i + 1, len(code)):
            chunks.append(Chunk(repo, rel, ext, lang_label, "function_declaration",
                                name, i + 1, end + 1, code))
    return chunks


def extract_chunks(repo: str, repo_dir: Path, file_path: Path) -> List[Chunk]:
    rel = file_path.relative_to(repo_dir).as_posix()
    if _TS_AVAILABLE:
        try:
            return _extract_ts(repo, repo_dir, file_path, rel)
        except Exception:
            pass
    try:
        return _fallback_chunks(repo, file_path, rel)
    except Exception:
        return []


# ----------------------------------------------------------------------------
# Git history mining
# ----------------------------------------------------------------------------
def _norm_ws(text: str) -> str:
    text = re.sub(r"\s+", "", text)
    text = text.replace("'", '"')
    return re.sub(r",(?=[)\]])", "", text)


def _is_formatting_only(diff: str) -> bool:
    removed = [l[1:] for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    added = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    return _norm_ws("".join(removed)) == _norm_ws("".join(added))


def _changed_lines(commit: Dict) -> str:
    return " ".join(
        l.strip() for l in commit.get("diff", "").splitlines()
        if l[:1] in "+-" and not l.startswith(("+++", "---")) and l[1:].strip()
    )


def mine_history(repo_dir: Path, chunk: Chunk, max_commits: int = 3, timeout: int = 12) -> List[Dict]:
    if not chunk.file_path:
        return []
    cmd = ["git", "log", f"--max-count={max_commits * 4}",
           f"-L{chunk.start_line},{chunk.end_line}:{chunk.file_path}"]
    try:
        result = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True,
                                timeout=timeout, encoding="utf-8", errors="ignore")
        if result.returncode != 0:
            return []
        out = result.stdout
    except Exception:
        return []

    commits: List[Dict] = []
    cur = None
    state = None
    for line in out.splitlines():
        if line.startswith("commit "):
            cur = {"hash": line.split()[1][:8], "author": "", "date": "", "message": "", "diff": ""}
            commits.append(cur)
            state = "header"
        elif cur is None:
            continue
        elif state == "header" and line.startswith("Author:"):
            cur["author"] = line.split(":", 1)[1].strip()
        elif state == "header" and line.startswith("Date:"):
            cur["date"] = line.split(":", 1)[1].strip()
            state = "message"
        elif state == "message" and line.startswith("diff --git"):
            state = "diff"
            cur["diff"] = line
        elif state == "message":
            if line.startswith("    ") and line.strip() and not cur["message"]:
                cur["message"] = line.strip()
        elif state == "diff":
            cur["diff"] += "\n" + line

    commits = [c for c in commits if c["message"]]
    commits = [c for c in commits if not _is_formatting_only(c.get("diff", ""))]
    commits = commits[:max_commits]
    for c in commits:
        d = c["diff"].splitlines()
        if len(d) > 40:
            c["diff"] = "\n".join(d[:40] + [f"... ({len(d) - 40} more diff lines)"])
    return commits


# ----------------------------------------------------------------------------
# SQLite store
# ----------------------------------------------------------------------------
class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    repo TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    start_line INTEGER,
                    end_line INTEGER,
                    code TEXT NOT NULL,
                    commit_messages TEXT,
                    history_text TEXT,
                    commits_json TEXT,
                    code_embedding TEXT,
                    hist_embedding TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_repo ON chunks(repo)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(repo, file_path)")
            conn.commit()

    def reset_repo(self, repo: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chunks WHERE repo = ?", (repo,))
            conn.commit()

    def insert_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        rows = []
        for c in chunks:
            rows.append((
                c.chunk_id(), c.repo, c.file_path, c.language, c.node_type, c.name,
                c.start_line, c.end_line, c.code,
                " | ".join(m["message"] for m in c.commits), c.history_text,
                json.dumps(c.commits), json.dumps(c.code_embedding), json.dumps(c.history_embedding),
            ))
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (chunk_id, repo, file_path, language, node_type, name, start_line, end_line,
                 code, commit_messages, history_text, commits_json, code_embedding, hist_embedding)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def load_repo(self, repo: str) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE repo = ?", (repo,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["code_embedding"] = json.loads(d.get("code_embedding") or "[]")
            except Exception:
                d["code_embedding"] = []
            try:
                d["hist_embedding"] = json.loads(d.get("hist_embedding") or "[]")
            except Exception:
                d["hist_embedding"] = []
            try:
                d["commits"] = json.loads(d.get("commits_json") or "[]")
            except Exception:
                d["commits"] = []
            out.append(d)
        return out

    def repo_stats(self, repo: str) -> Dict:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) n, COUNT(DISTINCT file_path) files, "
                "COUNT(DISTINCT language) langs FROM chunks WHERE repo = ?", (repo,)
            ).fetchone()
        return {"chunks": row["n"], "files": row["files"], "languages": row["langs"]}

    def known_repos(self) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT repo FROM chunks").fetchall()
        return [r["repo"] for r in rows]


# ----------------------------------------------------------------------------
# Retrieval (hybrid vector + lexical + RRF + history boost)
# ----------------------------------------------------------------------------
def _lexical_score(query: str, row: Dict) -> float:
    q = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", (query or "").lower()))
    if not q:
        return 0.0
    hay = " ".join([
        row.get("name", ""), row.get("file_path", ""), row.get("code", ""),
        row.get("commit_messages", "") or "",
    ]).lower()
    hits = sum(1 for tok in q if tok in hay)
    return hits / len(q)


def retrieve(store: Store, repo: str, query_text: str, top_k: int = 5) -> Dict:
    t0 = time.perf_counter()
    qvec = Embedder.get().encode([query_text])[0]
    embed_ms = (time.perf_counter() - t0) * 1000.0

    rows = store.load_repo(repo)
    if not rows:
        return {"items": [], "embed_ms": embed_ms, "retrieval_ms": 0.0, "pool": 0}

    t1 = time.perf_counter()
    code_mat = np.array([r["code_embedding"] for r in rows], dtype=float)
    hist_mat = np.array([r["hist_embedding"] for r in rows], dtype=float)

    def cos_matrix(mat: np.ndarray) -> np.ndarray:
        if mat.size == 0:
            return np.zeros(len(rows))
        norms = np.linalg.norm(mat, axis=1)
        qn = np.linalg.norm(qvec)
        denom = norms * (qn or 1.0)
        denom[denom == 0] = 1.0
        return (mat @ qvec) / denom

    code_sim = cos_matrix(code_mat)
    hist_sim = cos_matrix(hist_mat) if hist_mat.size else np.zeros(len(rows))
    vec_score = 0.7 * code_sim + 0.3 * hist_sim
    lex_score = np.array([_lexical_score(query_text, r) for r in rows], dtype=float)

    vec_rank = np.argsort(-vec_score, kind="stable").argsort(kind="stable") + 1
    lex_rank = np.argsort(-lex_score, kind="stable").argsort(kind="stable") + 1
    rrf = 1.0 / (60.0 + vec_rank) + 1.0 / (60.0 + lex_rank)
    hist_boost = np.where(
        np.array([bool((r.get("history_text") or "").strip()) for r in rows]) & (lex_score > 0),
        0.002, 0.0,
    )
    final = rrf + hist_boost
    order = np.argsort(-final, kind="stable")[:top_k]

    items = []
    for idx in order:
        r = rows[int(idx)]
        items.append({
            "repo": r["repo"],
            "file_path": r["file_path"],
            "language": r["language"],
            "node_type": r["node_type"],
            "name": r["name"],
            "start_line": r["start_line"],
            "end_line": r["end_line"],
            "code": r["code"],
            "commit_messages": r.get("commit_messages") or "",
            "commits": r.get("commits") or [],
            "code_sim": round(float(code_sim[idx]), 4),
            "hist_sim": round(float(hist_sim[idx]), 4),
            "vec_score": round(float(vec_score[idx]), 4),
            "lex_score": round(float(lex_score[idx]), 4),
            "final_score": round(float(final[idx]), 6),
        })
    retrieval_ms = (time.perf_counter() - t1) * 1000.0
    return {"items": items, "embed_ms": embed_ms, "retrieval_ms": retrieval_ms, "pool": len(rows)}


# ----------------------------------------------------------------------------
# Traceback parsing
# ----------------------------------------------------------------------------
PY_TRACE_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>[^\n]+))?')
JS_TRACE_RE = re.compile(r"at (?:(?P<func>[^\s()]+) \()?(?P<file>[^():\n]+):(?P<line>\d+):(?P<col>\d+)\)?")
GO_TRACE_RE = re.compile(r"(?P<file>[/\\\w\-.]+\.go):(?P<line>\d+)")
GEN_TRACE_RE = re.compile(r"(?P<file>[\w./\\-]+\.(?:py|js|ts|tsx|jsx|mjs|cjs|go|java|rb|rs|php|cs|cpp|c|kt|swift)):(?P<line>\d+)")
ERR_LINE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|panic))\s*:?\s*(.*)")


def parse_error_traceback(text: str) -> Dict:
    text = text or ""
    lines = text.strip().splitlines()
    frames = []
    seen = set()
    for ln in lines:
        m = PY_TRACE_RE.search(ln)
        if m:
            key = ("py", m.group("file"), int(m.group("line")), (m.group("func") or "<module>").strip())
            if key not in seen:
                seen.add(key)
                frames.append({"language": "python", "file": key[1], "line": key[2], "function": key[3]})
            continue
        m = JS_TRACE_RE.search(ln)
        if m:
            key = ("js", m.group("file"), int(m.group("line")), (m.group("func") or "<anon>").strip())
            if key not in seen:
                seen.add(key)
                frames.append({"language": "javascript", "file": key[1], "line": key[2], "function": key[3]})
            continue
        m = GO_TRACE_RE.search(ln)
        if m:
            key = ("go", m.group("file"), int(m.group("line")), "<go>")
            if key not in seen:
                seen.add(key)
                frames.append({"language": "go", "file": key[1], "line": key[2], "function": key[3]})
            continue
        m = GEN_TRACE_RE.search(ln)
        if m:
            key = ("gen", m.group("file"), int(m.group("line")), "<unknown>")
            if key not in seen:
                seen.add(key)
                frames.append({"language": "generic", "file": key[1], "line": key[2], "function": key[3]})

    err_type, err_msg = "UnknownError", ""
    for ln in reversed(lines):
        m = ERR_LINE_RE.search(ln.strip())
        if m:
            err_type, err_msg = m.group(1).strip(), m.group(2).strip()
            break
    if err_type == "UnknownError" and lines:
        err_msg = lines[-1].strip()

    last = frames[-1] if frames else {}
    return {
        "error_type": err_type,
        "error_message": err_msg,
        "frames": frames,
        "file": last.get("file", ""),
        "line": last.get("line", 0),
        "function": last.get("function", ""),
    }


def build_query(parsed: Dict) -> str:
    parts = [parsed.get("error_type", ""), parsed.get("error_message", "")]
    for f in parsed.get("frames", [])[:4]:
        parts.append(f"{Path(f['file']).name} {f.get('function', '')} line {f.get('line', '')}")
    return " ".join(p for p in parts if p)[:600]


# ----------------------------------------------------------------------------
# Indexing pipeline
# ----------------------------------------------------------------------------
def index_repo(
    url: str,
    store: Store,
    progress: Callable[[str, int], None] | None = None,
) -> Dict:
    def report(msg: str, pct: int) -> None:
        if progress:
            progress(msg, pct)

    name = repo_name_from_url(url)
    repo_dir = config.WORKSPACE_DIR / name

    report("Cloning repository...", 5)
    clone_repo(url, repo_dir, config.CLONE_DEPTH)

    report("Discovering source files...", 20)
    files = select_files(repo_dir, config.MAX_FILES_PER_REPO)
    if not files:
        raise RuntimeError("No supported source files found in this repository.")

    report(f"Chunking {len(files)} files with AST parser...", 32)
    chunks: List[Chunk] = []
    for f in files:
        chunks.extend(extract_chunks(name, repo_dir, f))
        if len(chunks) >= config.MAX_CHUNKS_PER_REPO:
            break
    chunks = chunks[: config.MAX_CHUNKS_PER_REPO]
    if not chunks:
        raise RuntimeError("Could not extract any code chunks from this repository.")

    report("Mining real git history (git log -L)...", 46)
    budget_start = time.perf_counter()
    total = len(chunks)
    for i, c in enumerate(chunks):
        if time.perf_counter() - budget_start > config.HISTORY_TIME_BUDGET_S:
            break
        c.commits = mine_history(repo_dir, c, max_commits=config.MAX_HISTORY_COMMITS)
        c.history_text = " | ".join(_changed_lines(x) for x in c.commits)[:1500]
        if i % 20 == 0:
            pct = 46 + int(20 * (i / max(1, total)))
            report(f"Mined history for {i}/{total} chunks...", pct)

    report(f"Embedding {len(chunks)} chunks...", 70)
    emb = Embedder.get()
    code_vecs = emb.encode([c.code for c in chunks])
    hist_vecs = emb.encode([
        c.history_text if c.history_text.strip() else f"{c.name} {c.file_path}" for c in chunks
    ])
    for c, cv, hv in zip(chunks, code_vecs, hist_vecs):
        c.code_embedding = np.asarray(cv, dtype=float).tolist()
        c.history_embedding = np.asarray(hv, dtype=float).tolist()

    report("Storing chunks + embeddings in database...", 88)
    store.reset_repo(name)
    inserted = store.insert_chunks(chunks)

    report("Reading commit history...", 95)
    commits = read_commits(repo_dir, limit=40)
    branch = current_branch(repo_dir)

    langs = sorted({c.language for c in chunks})
    languages = []
    for lang in langs:
        languages.append({
            "name": lang,
            "chunks": sum(1 for c in chunks if c.language == lang),
        })

    chunk_rows = [
        {
            "file_path": c.file_path,
            "name": c.name,
            "language": c.language,
            "node_type": c.node_type,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "commits": len(c.commits),
        }
        for c in chunks
    ]

    summary = {
        "name": name,
        "url": url,
        "branch": branch,
        "files_indexed": len(files),
        "chunks_indexed": inserted,
        "languages": languages,
        "commits": commits,
        "chunks": chunk_rows[:250],
        "embedding_backend": emb.backend,
        "tree_sitter": _TS_AVAILABLE,
        "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report("Indexing complete.", 100)
    return summary
