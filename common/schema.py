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
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})
    return _clean(raw, defs)


def _clean(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:  # e.g. {"$ref": "#/$defs/Step"} -> the Step schema itself
            return _clean(defs[node["$ref"].split("/")[-1]], defs)
        return {k: _clean(v, defs) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_clean(item, defs) for item in node]
    return node
