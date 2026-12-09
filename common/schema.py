"""Turn a Pydantic model into the clean JSON schema an LLM API expects.

Pydantic adds things LLM APIs don't need or don't accept everywhere:
- cosmetic "title" keys on the model and on every field
- "$defs" + "$ref" pointers when one model contains another
This module removes the titles and copies each referenced definition into place ("inlining").
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


def llm_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The clean JSON schema of a Pydantic model."""
    return clean_schema(model.model_json_schema())


def clean_schema(raw: dict[str, Any]) -> dict[str, Any]:
    """Clean any JSON schema (e.g. one discovered from an MCP server): drop titles, inline $refs."""
    raw = dict(raw)
    defs = raw.pop("$defs", {})
    return _clean(raw, defs)


def _clean(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:  # e.g. {"$ref": "#/$defs/Step"} -> the Step schema itself
            return _clean(defs[node["$ref"].split("/")[-1]], defs)
        cleaned = {}
        for key, value in node.items():
            if key == "title":
                continue  # the cosmetic title of a schema
            if key == "properties" and isinstance(value, dict):
                # Keys here are FIELD NAMES, not schema keywords: a field may be called "title"!
                cleaned[key] = {name: _clean(sub, defs) for name, sub in value.items()}
            else:
                cleaned[key] = _clean(value, defs)
        return cleaned
    if isinstance(node, list):
        return [_clean(item, defs) for item in node]
    return node
