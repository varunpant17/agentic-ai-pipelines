"""Shared building blocks used by every project: LLM client, tools, structured output, agent loop, tracing."""
import sys

# Windows terminals (and redirected output) may use a legacy code page that cannot print
# emoji. Switch stdout/stderr to UTF-8, replacing anything unprintable instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
