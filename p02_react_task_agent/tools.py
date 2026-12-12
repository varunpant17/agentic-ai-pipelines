"""Four file tools, locked inside a sandbox.

An agent that can touch files is powerful and dangerous. The rule used by real
products is LEAST PRIVILEGE: give the agent only what the task needs.
- READ:  anything inside `workspace/`
- WRITE: only inside `output/`
- No shell tool on purpose: a shell can do anything, so one prompt injection = full access.
"""
from pathlib import Path

from pydantic import BaseModel, Field

from common.tools import Tool, ToolRegistry

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE = PROJECT_DIR / "workspace"   # read-only area the agent explores
OUTPUT = PROJECT_DIR / "output"         # the only place the agent may write

MAX_READ_CHARS = 4000     # one tool result must not flood the context window
MAX_SEARCH_HITS = 30
SKIP_DIRS = {"__pycache__", ".git", ".venv", "node_modules"}


class SandboxError(ValueError):
    """The requested path is outside the allowed folder."""


def resolve_inside(base: Path, relative: str) -> Path:
    """Turn a path the model wrote into a real path, refusing anything outside `base`.

    `.resolve()` collapses `..` and follows links, so tricks like `../../.env` end up
    outside `base` and are refused. Absolute paths are refused too.
    """
    if Path(relative).is_absolute():
        raise SandboxError(f"use a path relative to the folder, not an absolute path: {relative}")
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise SandboxError(f"access denied: {relative!r} is outside the allowed folder")
    if path.name == ".env" or path.name.startswith(".env."):
        raise SandboxError("access denied: secret files are off-limits")
    return path


# --------------------------------------------------------------------------- the tools
class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Folder inside the workspace, e.g. '.' or 'shop/payments'")


def list_dir(path: str = ".") -> list[str]:
    folder = resolve_inside(WORKSPACE, path)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {path}")
    return sorted(f"{p.name}/" if p.is_dir() else p.name
                  for p in folder.iterdir() if p.name not in SKIP_DIRS)


class ReadFileArgs(BaseModel):
    path: str = Field(description="File inside the workspace, e.g. 'shop/cart.py'")


def read_file(path: str) -> dict:
    file = resolve_inside(WORKSPACE, path)
    if not file.is_file():
        raise ValueError(f"not a file: {path}")
    text = file.read_text(encoding="utf-8", errors="replace")
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(text.splitlines(), 1))
    return {"path": path, "content": numbered[:MAX_READ_CHARS], "truncated": len(numbered) > MAX_READ_CHARS}


class SearchArgs(BaseModel):
    text: str = Field(description="Exact text to find (case-sensitive), e.g. 'TODO'")
    path: str = Field(default=".", description="Folder to search under")


def search_text(text: str, path: str = ".") -> dict:
    """Like `grep -rn`: every line containing `text`, as 'file:line: content'."""
    if not text:
        raise ValueError("search text must not be empty")
    folder = resolve_inside(WORKSPACE, path)
    hits = []
    for file in sorted(folder.rglob("*")):
        if not file.is_file() or SKIP_DIRS.intersection(file.relative_to(folder).parts):
            continue
        for number, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if text in line:
                hits.append(f"{file.relative_to(WORKSPACE).as_posix()}:{number}: {line.strip()}")
    return {"matches": hits[:MAX_SEARCH_HITS], "total": len(hits), "truncated": len(hits) > MAX_SEARCH_HITS}


class WriteFileArgs(BaseModel):
    path: str = Field(description="File name inside the output folder, e.g. 'todo_report.md'")
    content: str = Field(description="The full text to write")


def write_file(path: str, content: str) -> dict:
    # Tasks say "write output/report.md" while paths here are relative to the output folder: accept both,
    # or "output/report.md" silently becomes output/output/report.md (a bug found by project 14's evals).
    path = path.replace("\\", "/").removeprefix("./").removeprefix("output/")
    file = resolve_inside(OUTPUT, path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")
    # A clear confirmation: the agent can't list the output folder, so it must not need to "check".
    return {"written": f"output/{path}", "chars": len(content), "status": "saved: no need to verify"}


TOOLS = ToolRegistry([
    Tool("list_dir", "List files and folders in a workspace folder. Use first to see what exists.", ListDirArgs, list_dir),
    Tool("search_text", "Find every line containing some text across the workspace (like grep). "
                        "Faster than reading every file.", SearchArgs, search_text),
    Tool("read_file", "Read one workspace file, with line numbers.", ReadFileArgs, read_file),
    Tool("write_file", "Write a file into the output folder (the ONLY writable place), e.g. path "
                       "'todo_report.md'. Use only when the task asks for a file.", WriteFileArgs, write_file,
         side_effect=True),
])
