"""The nine example schemas shipped in ``schemas/``.

Two rules come from constrained decoding, so a violation stays silent until a
provider rejects the request or a value turns out unreachable: strict outputs
require every property (an optional value is nullable), and a nullable enum
must list ``null``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SCHEMAS_DIR = Path(__file__).resolve().parents[1] / "schemas"
EXPECTED = {
    "price_list_entries": "PriceListEntries",
    "wage_records": "WageRecords",
    "trade_records": "TradeRecords",
    "probate_inventories": "ProbateInventories",
    "census_households": "CensusHouseholds",
    "parish_register_events": "ParishRegisterEvents",
    "bibliographic_catalogue_entries": "BibliographicCatalogueEntries",
    "correspondence_metadata": "CorrespondenceMetadata",
    "secondary_literature_pages": "SecondaryLiteraturePages",
}
ADMINISTRATIVE_FIELDS = {"source_page", "notes"}


def _load(stem: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _nodes(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every JSON object below *node*."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _nodes(value)
    elif isinstance(node, list):
        for value in node:
            yield from _nodes(value)


def test_the_folder_holds_exactly_the_examples() -> None:
    assert sorted(path.stem for path in SCHEMAS_DIR.glob("*.json")) == sorted(EXPECTED)


def test_every_example_has_the_header_and_entry_fields() -> None:
    for stem, name in EXPECTED.items():
        document = _load(stem)
        assert document["name"] == name
        assert document["schema_version"] == "1.0", stem
        assert document["type"] == "json_schema", stem
        assert document["strict"] is True, stem
        assert document["description"].strip(), stem
        properties = document["schema"]["properties"]
        assert set(properties) == {"contains_no_content_of_requested_type", "entries"}
        flag = properties["contains_no_content_of_requested_type"]
        assert flag["type"] == "boolean", stem
        fields = properties["entries"]["items"]["properties"]
        assert set(fields) >= ADMINISTRATIVE_FIELDS, stem
        assert 5 <= len(set(fields) - ADMINISTRATIVE_FIELDS) <= 10, stem
        for field, spec in fields.items():
            assert spec.get("description", "").strip(), (stem, field)


def test_every_example_satisfies_the_strict_rules() -> None:
    violations: list[str] = []
    for stem in EXPECTED:
        for node in _nodes(_load(stem)["schema"]):
            if node.get("type") == "object" or "properties" in node:
                properties = node.get("properties", {})
                if node.get("additionalProperties") is not False:
                    violations.append(f"{stem}: open object: {sorted(properties)}")
                if set(node.get("required", [])) != set(properties):
                    violations.append(f"{stem}: required differs: {sorted(properties)}")
            enum, kinds = node.get("enum"), node.get("type")
            nullable = isinstance(kinds, list) and "null" in kinds
            if nullable and isinstance(enum, list) and None not in enum:
                violations.append(f"{stem}: nullable enum without null: {enum}")
    assert violations == []


def test_nested_structures_follow_the_source_type() -> None:
    probate = _load("probate_inventories")["schema"]["properties"]["entries"]["items"]
    assert probate["properties"]["items"]["type"] == "array"
    assert set(probate["properties"]["items"]["items"]["properties"]) == {
        "description",
        "quantity",
        "appraised_value",
    }
    parish = _load("parish_register_events")["schema"]["properties"]["entries"]["items"]
    persons = parish["properties"]["persons"]["items"]["properties"]
    assert set(persons) == {"name", "role"}
