"""Checks of the characterization harness: argument building, seams, batch fake."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
from typing import Any

import pytest

from chronominer.cli.parser import build_parser
from tests.characterization.adapter import (
    DEFAULT_SCHEMA,
    RUN_TOOL_KEYWORDS,
    build_argv,
    load_schema,
    run_tool,
)
from tests.characterization.fakes import example_payload, record_unit
from tests.characterization.fakes_batch import FakeBatchService
from tests.characterization.inputs import ledger_text
from tests.characterization.seams import load_tool_modules, replace, tool_modules

pytestmark = pytest.mark.integration

_RUN_TOOL_OWN = {"command", "llm", "root", "config", "env", "batch_service"}
_SAMPLES: dict[str, Any] = {
    "schema": DEFAULT_SCHEMA,
    "provider": "anthropic",
    "input": "docs/ledger.txt",
    "output": "out",
    "output_mode": "mirror",
    "input_type": "text",
    "chunking": "line_ranges",
    "chunk_size": 100,
    "first_n_chunks": 2,
    "last_n_chunks": 2,
    "page_range": "1-2",
    "batch": True,
    "resume": True,
    "force": True,
    "dry_run": True,
    "json": True,
    "quiet": True,
    "model": "gpt-5.2",
    "reasoning_effort": "low",
    "verbosity": "low",
    "max_output_tokens": 512,
    "temperature": 0.5,
    "top_p": 0.9,
    "context": "none",
    "fallback_context": "grain ledgers",
    "context_image": True,
    "concurrency_limit": 2,
    "delay": 0.5,
    "image_detail": "high",
    "service_tier": "flex",
    "tokens": 100,
    "context_window": 4,
    "files": ["ledger_temp.jsonl"],
    "verbose": True,
}
_REQUIRED: dict[str, dict[str, Any]] = {
    "generate_line_ranges": {"input": "docs"},
    "adjust_line_ranges": {"input": "docs/ledger.txt"},
}


def test_every_run_tool_keyword_becomes_parsed_arguments(tmp_path: Path) -> None:
    params = set(inspect.signature(run_tool).parameters) - _RUN_TOOL_OWN
    assert params == set().union(*RUN_TOOL_KEYWORDS.values())
    assert params <= set(_SAMPLES)

    for command, names in RUN_TOOL_KEYWORDS.items():
        for name in sorted(names):
            keywords = {**_REQUIRED.get(command, {}), name: _SAMPLES[name]}
            argv, _ = build_argv(command, keywords, root=tmp_path)  # type: ignore[arg-type]
            build_parser().parse_args(argv)


def test_a_keyword_the_command_lacks_raises() -> None:
    with pytest.raises(TypeError, match="tokens"):
        build_argv("extract", {"tokens": 100})


def test_replace_swaps_the_object_in_every_tool_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chronominer.settings as settings_module

    original = settings_module.Settings
    load_tool_modules()
    binders = [
        module
        for module in tool_modules()
        if any(value is original for value in vars(module).values())
    ]
    assert len(binders) > 1
    assert {module.__name__.split(".")[0] for module in binders} == {"chronominer"}
    stand_in = object()

    with monkeypatch.context() as mp:
        replaced = replace(mp, "chronominer.settings", "Settings", stand_in)

        assert replaced is original
        for module in binders:
            assert not any(value is original for value in vars(module).values())
            assert any(value is stand_in for value in vars(module).values())

    for module in binders:
        assert any(value is original for value in vars(module).values())


def test_openai_batch_fake_answers_schema_json_from_the_nested_body(
    fake_batch: FakeBatchService,
) -> None:
    schema = load_schema(DEFAULT_SCHEMA)
    assert schema is not None
    body = {
        "model": "gpt-5.2",
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": "Extract the records."}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"Input text:\n{ledger_text(2)}"}
                ],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema["name"],
                "schema": schema["schema"],
                "strict": True,
            }
        },
    }
    line = {"custom_id": "ledger-chunk-1", "method": "POST", "url": "/v1/responses"}
    payload = json.dumps({**line, "body": body}) + "\n"
    client = fake_batch.client_class("openai")()

    uploaded = client.files.create(
        file=io.BytesIO(payload.encode("utf-8")), purpose="batch"
    )
    created = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/responses",
        completion_window="24h",
    )
    finished = client.batches.retrieve(created.id)
    output = client.files.content(finished.output_file_id).read().decode("utf-8")
    result = json.loads(output.splitlines()[0])
    output_text = result["response"]["body"]["output"][0]["content"][0]["text"]

    assert finished.status == "completed"
    assert json.loads(output_text) == example_payload(schema["schema"], record_unit(0))
