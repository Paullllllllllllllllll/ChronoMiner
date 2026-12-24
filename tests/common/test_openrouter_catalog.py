"""The stored copy of OpenRouter's catalog and what it changes in a request."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chronominer.common.capabilities import Capabilities, resolve_capabilities
from chronominer.common.capability_facts import ROUTED_FACTS
from chronominer.common.capability_table import (
    ROUTED_MODELS,
    TABLE,
    TableExtension,
    build_table,
)
from chronominer.common.openrouter_catalog import (
    CATALOG_FILE,
    capability_fields,
    load_catalog,
    render_catalog,
)
from chronominer.common.request_options import (
    EFFORT_ORDER,
    ROUTED_LIMIT,
    OutputLimits,
    openrouter_reasoning,
)

TEXT = {"input_modalities": ["text"], "output_modalities": ["text"]}
IMAGE = {"input_modalities": ["text", "image"], "output_modalities": ["text"]}


def _listed(name: str, **values: Any) -> dict[str, Any]:
    """Return one item of OpenRouter's model list."""
    return {
        "id": name,
        "context_length": 1000,
        "architecture": TEXT,
        "supported_parameters": ["temperature"],
        "top_provider": {"max_completion_tokens": 900},
        **values,
    }


def _caps(model: str) -> Capabilities:
    return resolve_capabilities(model, TABLE)


def test_the_list_becomes_one_entry_per_synchronous_text_model(tmp_path: Path) -> None:
    listed = [
        _listed(
            "Vendor/Reader",
            architecture=IMAGE,
            supported_parameters=["top_p", "reasoning", "structured_outputs", "seed"],
            reasoning={"mandatory": True, "supported_efforts": ["max", "high", "low"]},
        ),
        _listed("vendor/reader:batch"),
        _listed("vendor/reader:free"),
        _listed(
            "vendor/painter",
            architecture={**IMAGE, "output_modalities": ["image"]},
        ),
    ]
    path = tmp_path / "models.json"
    path.write_text(render_catalog(listed, "2026-01-02"), encoding="utf-8")

    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["read"] == "2026-01-02"
    assert sorted(stored["models"]) == ["vendor/reader", "vendor/reader:free"]
    assert load_catalog(path)["vendor/reader"] == {
        "supports_vision": True,
        "max_context_tokens": 1000,
        "supports_structured_output": True,
        "supports_json_mode": False,
        "is_reasoning_model": True,
        "supports_temperature": False,
        "supports_top_p": True,
        "reasoning_efforts": ("low", "high", "max"),
        "supports_reasoning_effort": True,
    }


def test_an_empty_list_is_refused() -> None:
    with pytest.raises(ValueError, match="no text model"):
        render_catalog([], "2026-01-02")


def test_unnamed_parameters_leave_the_support_to_the_family_rule() -> None:
    assert capability_fields({"context": 5, "image": False}) == {
        "supports_vision": False,
        "max_context_tokens": 5,
    }


@pytest.mark.parametrize(("mandatory", "control"), [(True, False), (False, True)])
def test_reasoning_without_levels_is_controlled_only_where_it_can_stop(
    mandatory: bool, control: bool
) -> None:
    entry = {"context": 5, "image": False, "accepts": ["reasoning"]}
    fields = capability_fields({**entry, "mandatory": mandatory})

    assert fields["is_reasoning_model"] is True
    assert fields["supports_reasoning_effort"] is control


def test_the_stored_copy_is_complete_and_ordered() -> None:
    stored = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))["models"]

    assert len(stored) > 300
    assert list(stored) == sorted(stored)
    for name, entry in stored.items():
        efforts = entry.get("efforts", [])
        assert efforts == sorted(efforts, key=EFFORT_ORDER.index), name


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # Image models the name rules read as text-only.
        ("mistralai/mistral-5-flash", {"supports_vision": True}),
        ("meta-llama/llama-4-maverick", {"supports_vision": True}),
        ("meta/muse-glimmer-1.5", {"supports_vision": True}),
        # Text models the name rules read as image models.
        ("openai/gpt-oss-120b", {"supports_vision": False}),
        ("deepseek/deepseek-v3.2", {"supports_vision": False}),
        ("z-ai/glm-5.3", {"supports_vision": False}),
        # The levels and samplers of the newest models.
        (
            "anthropic/claude-opus-5.6",
            {
                "reasoning_efforts": ("low", "medium", "high", "xhigh", "max"),
                "supports_temperature": False,
                "max_context_tokens": 1000000,
            },
        ),
        ("z-ai/glm-5.4", {"reasoning_efforts": ("low", "high", "max")}),
        # The vendor's documentation corrects the catalog.
        (
            "google/gemini-helium",
            {
                "supports_vision": True,
                "supports_temperature": False,
                "supports_top_p": False,
                "reasoning_efforts": ("minimal", "low", "medium", "high", "xhigh"),
            },
        ),
        (
            "mistralai/mistral-large-4-0",
            {"reasoning_efforts": ("low", "medium", "high")},
        ),
        ("moonshotai/kimi-k3.1-pro", {"supports_temperature": False}),
        ("openai/gpt-5.4-pro", {"supports_structured_output": False}),
        # A correction holds for the aliases and variants of its model.
        ("~moonshotai/kimi-pro-latest", {"reasoning_efforts": ("low", "high", "max")}),
        ("moonshotai/kimi-k3:tee", {"reasoning_efforts": ("low", "high", "max")}),
        ("~google/gemini-helium-latest", {"supports_temperature": False}),
    ],
)
def test_an_exact_id_takes_the_catalog_and_its_corrections(
    model: str, expected: dict[str, Any]
) -> None:
    caps = _caps(model)

    assert {name: getattr(caps, name) for name in expected} == expected


def test_a_variant_takes_its_own_entry_or_that_of_its_model() -> None:
    model = "mistralai/mistral-5-flash"
    assert f"{model}:nitro" not in ROUTED_MODELS
    routed = _caps(f"{model}:nitro")

    assert routed.supports_vision is True
    assert routed.reasoning_efforts == _caps(model).reasoning_efforts
    assert routed.model_name == f"{model}:nitro"


def test_an_unlisted_id_keeps_its_family_rule() -> None:
    caps = _caps("mistralai/mistral-unlisted")

    assert (caps.family, caps.supports_vision) == ("openrouter-mistral", False)


def test_only_openrouter_ids_read_the_catalog() -> None:
    model = "mistralai/mistral-5-flash"
    assert resolve_capabilities(model, TABLE, "custom").supports_vision is False


def test_an_extended_table_reads_the_catalog_too() -> None:
    table = build_table(TableExtension(family_extras={"openrouter": {"flag": True}}))
    caps = resolve_capabilities("mistralai/mistral-5-flash", table)

    assert caps.supports_vision is True


def test_the_catalog_sets_no_output_limit() -> None:
    limits = OutputLimits(conservative=4096, routed=ROUTED_LIMIT)
    caps = _caps("openai/gpt-6-luna")

    assert not any("max_output_tokens" in fields for fields in ROUTED_MODELS.values())
    assert limits.resolve("openrouter", None, caps) == ROUTED_LIMIT


def test_every_correction_changes_a_listed_model() -> None:
    catalog = load_catalog()
    idle = [
        (model, fact.field)
        for fact in ROUTED_FACTS
        for model in fact.ids
        if catalog[model].get(fact.field) == fact.value
    ]

    assert idle == []


@pytest.mark.parametrize(
    ("model", "effort", "sent"),
    [
        # Documented levels are sent as levels, max included.
        ("anthropic/claude-opus-5.6", "high", {"effort": "high"}),
        ("google/gemini-helium", "max", {"effort": "xhigh"}),
        ("z-ai/glm-5.4", "medium", {"effort": "high"}),
        ("z-ai/glm-5.4", "max", {"effort": "max"}),
        # Reasoning that cannot stop takes the lowest level.
        ("anthropic/claude-opus-5.6", "none", {"effort": "low"}),
        # A Claude model without documented levels takes a budget.
        ("anthropic/claude-haiku-4.5", "high", {"max_tokens": 32000}),
        ("deepseek/deepseek-chat-v3.1", "high", {"enabled": True}),
        ("openai/gpt-oss-safeguard-20b", "high", None),
    ],
)
def test_the_reasoning_object_follows_the_listed_control(
    model: str, effort: str, sent: dict[str, Any] | None
) -> None:
    assert openrouter_reasoning(model, effort, _caps(model), 64000) == sent
