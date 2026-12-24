"""A dated copy of OpenRouter's model catalog, one compact entry per model id.

``openrouter_models.json`` beside this module holds what OpenRouter's public
model list states about each text model: image input, the parameters it
accepts, its reasoning efforts and its context length.
:mod:`.capability_table` lays these values over the family rule that matches
an OpenRouter id. Nothing is fetched while a tool runs; the file's ``read``
date says when the list was read. To renew it, run this module::

    uv run python -m <package>.common.openrouter_catalog

Three values of the list are left out. Its output limits are often a fixed
share of the context length instead of the model's limit, support for the
penalties may differ between the providers of a model, and ``:batch`` ids
need a batch endpoint the tools do not call.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "CATALOG_FILE",
    "CATALOG_URL",
    "capability_fields",
    "compact_entry",
    "load_catalog",
    "model_of",
    "render_catalog",
]

CATALOG_URL = "https://openrouter.ai/api/v1/models"
CATALOG_FILE = Path(__file__).with_name("openrouter_models.json")

_ACCEPTS: Mapping[str, str] = {
    "structured_outputs": "supports_structured_output",
    "response_format": "supports_json_mode",
    "reasoning": "is_reasoning_model",
    "temperature": "supports_temperature",
    "top_p": "supports_top_p",
}
"""The capability field of each request parameter an entry may list."""


def compact_entry(model: Mapping[str, Any]) -> dict[str, Any]:
    """Return the entry stored for *model*, one item of OpenRouter's list.

    ``accepts`` is missing where the list names no parameters, since the
    support is then unknown. ``efforts`` runs from the lowest to the highest
    level; ``mandatory`` marks reasoning that cannot be switched off;
    ``alias`` names the model a ``-latest`` id stands for.
    """
    entry: dict[str, Any] = {
        "context": model["context_length"],
        "image": "image" in model["architecture"]["input_modalities"],
    }
    parameters = model.get("supported_parameters")
    if parameters:
        entry["accepts"] = [name for name in _ACCEPTS if name in parameters]
    if alias := model.get("alias_target"):
        entry["alias"] = alias["slug"]
    reasoning = model.get("reasoning") or {}
    if reasoning.get("supported_efforts"):
        entry["efforts"] = list(reversed(reasoning["supported_efforts"]))
    if reasoning.get("mandatory"):
        entry["mandatory"] = True
    return entry


def capability_fields(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the capability fields a stored *entry* sets.

    A model that always reasons and offers no levels takes no reasoning
    control, so that none is sent.
    """
    fields: dict[str, Any] = {
        "supports_vision": entry["image"],
        "max_context_tokens": entry["context"],
    }
    accepts = entry.get("accepts")
    if accepts is not None:
        fields.update({field: name in accepts for name, field in _ACCEPTS.items()})
        efforts = tuple(entry.get("efforts", ()))
        fields["reasoning_efforts"] = efforts
        fields["supports_reasoning_effort"] = "reasoning" in accepts and (
            bool(efforts) or not entry.get("mandatory", False)
        )
    return fields


def _entries(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]]
    entries = json.loads(path.read_text(encoding="utf-8"))["models"]
    return entries


def load_catalog(path: Path = CATALOG_FILE) -> dict[str, dict[str, Any]]:
    """Return the capability fields of every model id in the stored copy."""
    return {name: capability_fields(entry) for name, entry in _entries(path).items()}


def model_of(path: Path = CATALOG_FILE) -> dict[str, str]:
    """Return the model behind every stored id.

    An alias stands for its target, any other id for itself without a
    ``:variant``.
    """
    return {
        name: entry.get("alias") or name.partition(":")[0]
        for name, entry in _entries(path).items()
    }


def render_catalog(models: Iterable[Mapping[str, Any]], read: str) -> str:
    """Return the file text for the listed *models*, one line per model id.

    Raises:
        ValueError: The list holds no text model.
    """
    entries = {
        model["id"].lower(): compact_entry(model)
        for model in models
        if "text" in model["architecture"]["output_modalities"]
        and not model["id"].endswith(":batch")
    }
    if not entries:
        raise ValueError("The model list holds no text model")
    lines = ",\n".join(
        f"    {json.dumps(name)}: {json.dumps(entries[name])}"
        for name in sorted(entries)
    )
    return (
        "{\n"
        f'  "source": {json.dumps(CATALOG_URL)},\n'
        f'  "read": {json.dumps(read)},\n'
        f'  "models": {{\n{lines}\n  }}\n'
        "}\n"
    )


def main() -> None:
    """Fetch OpenRouter's model list and rewrite the stored copy."""
    with urllib.request.urlopen(CATALOG_URL, timeout=60) as response:
        models = json.load(response)["data"]
    text = render_catalog(models, datetime.now(UTC).date().isoformat())
    CATALOG_FILE.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
