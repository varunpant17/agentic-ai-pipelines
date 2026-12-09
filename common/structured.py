"""Ask the model for JSON that matches a Pydantic model, and get a validated object back.

The rule from every parsing lesson: never trust model output. Even with a schema,
we VALIDATE, and on failure we send the error back so the model can fix its answer.
"""
from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from common.schema import llm_schema

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model failed to produce valid output after all retries."""


def generate(llm, messages: list[dict], model_cls: type[T], *, retries: int = 2,
             temperature: float | None = 0) -> T:
    """Call `llm` and return an instance of `model_cls`, retrying with error feedback."""
    schema = llm_schema(model_cls)
    history = list(messages)
    last_error = ""
    for _ in range(retries + 1):
        resp = llm.chat(history, json_schema=schema, temperature=temperature)
        try:
            return model_cls.model_validate_json(extract_json(resp.text or ""))
        except (ValidationError, ValueError) as e:
            last_error = str(e)
            # Show the model its own answer and what was wrong with it, then ask again.
            history += [
                {"role": "assistant", "content": resp.text or ""},
                {"role": "user", "content": f"That reply was invalid: {last_error[:500]}\n"
                                            f"Reply again with ONLY JSON matching this schema: {json.dumps(schema)}"},
            ]
    raise StructuredOutputError(f"no valid {model_cls.__name__} after {retries + 1} attempts: {last_error[:300]}")


def extract_json(text: str) -> str:
    """Strip ```json fences and any prose around the outermost JSON object."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the reply")
    return text[start:end + 1]
