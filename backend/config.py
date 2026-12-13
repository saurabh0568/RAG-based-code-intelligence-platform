"""Central configuration loaded from the project .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


# ---- LLM providers ----
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

# ---- Embeddings ----
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "all-MiniLM-L6-v2").strip()

# ---- Storage / workspace ----
def _path(name: str, default: Path) -> Path:
    raw = os.getenv(name) or str(default)
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p


SQLITE_PATH = _path("SQLITE_PATH", BASE_DIR / "data" / "rag.db")
WORKSPACE_DIR = _path("WORKSPACE_DIR", BASE_DIR / "repos")
STATE_PATH = _path("STATE_PATH", BASE_DIR / "data" / "state.json")

# ---- Indexing limits ----
MAX_FILES_PER_REPO = _int("MAX_FILES_PER_REPO", 45)
MAX_CHUNKS_PER_REPO = _int("MAX_CHUNKS_PER_REPO", 160)
TOP_K = _int("TOP_K", 5)
CLONE_DEPTH = _int("CLONE_DEPTH", 300)
HISTORY_TIME_BUDGET_S = _int("HISTORY_TIME_BUDGET_S", 90)
MAX_HISTORY_COMMITS = _int("MAX_HISTORY_COMMITS", 3)

FRONTEND_DIR = BASE_DIR / "frontend"

# Universal language map: extension -> (tree-sitter language name, display label)
LANG_BY_EXT = {
    ".py": ("python", "Python"),
    ".js": ("javascript", "JavaScript"),
    ".jsx": ("javascript", "JavaScript"),
    ".mjs": ("javascript", "JavaScript"),
    ".cjs": ("javascript", "JavaScript"),
    ".ts": ("typescript", "TypeScript"),
    ".tsx": ("tsx", "TypeScript"),
    ".java": ("java", "Java"),
    ".go": ("go", "Go"),
    ".rs": ("rust", "Rust"),
    ".c": ("c", "C"),
    ".h": ("c", "C"),
    ".cpp": ("cpp", "C++"),
    ".cc": ("cpp", "C++"),
    ".hpp": ("cpp", "C++"),
    ".cs": ("c_sharp", "C#"),
    ".rb": ("ruby", "Ruby"),
    ".php": ("php", "PHP"),
    ".kt": ("kotlin", "Kotlin"),
    ".swift": ("swift", "Swift"),
    ".scala": ("scala", "Scala"),
    ".lua": ("lua", "Lua"),
    ".sh": ("bash", "Bash"),
}

EXCLUDE_DIRS = {
    ".git", "venv", ".venv", "env", "build", "dist", "node_modules", "site-packages",
    "__pycache__", ".next", "target", "vendor", "bin", "obj", "coverage", ".idea", ".vscode",
    "tests", "test", "__tests__", "examples", "docs", ".github", ".mypy_cache", ".pytest_cache",
}

CHUNK_NODE_TYPES = {
    "function_definition", "function_declaration", "function_item", "method_definition",
    "method_declaration", "class_definition", "class_declaration", "class_specifier", "impl_item",
    "trait_item", "interface_declaration", "type_spec", "function_expression", "arrow_function",
    "lexical_declaration", "constructor_declaration", "func_literal", "method_spec",
}

NAME_FIELD_CANDIDATES = ("name", "declarator", "identifier", "property", "field_identifier")
