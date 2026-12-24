"""Tests for common/responses.py: how a model response ended."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_openai.chat_models.base import OpenAIRefusalError

from chronominer.common.responses import (
    ResponseOutcome,
    inspect_response,
    outcome_of,
)


def _filtered_message() -> AIMessage:
    return AIMessage(
        content=[],
        response_metadata={
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
        },
    )


def _truncated_message(text: str = "partial") -> AIMessage:
    return AIMessage(
        content=[{"type": "text", "text": text}],
        response_metadata={
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        },
    )


class TestInspectResponse:
    def test_responses_api_content_filter(self) -> None:
        outcome = inspect_response(_filtered_message())
        assert outcome.kind == "content_filter"
        assert outcome.reason == "incomplete_details.reason=content_filter"
        assert outcome.stops_page

    def test_responses_api_truncation_stops(self) -> None:
        outcome = inspect_response(_truncated_message())
        assert outcome.kind == "truncated"
        assert outcome.stops_page

    @pytest.mark.parametrize(
        ("metadata", "reason"),
        [
            ({"stop_reason": "max_tokens"}, "stop_reason=max_tokens"),
            (
                {"stop_reason": "model_context_window_exceeded"},
                "stop_reason=model_context_window_exceeded",
            ),
            ({"finish_reason": "MAX_TOKENS"}, "finish_reason=MAX_TOKENS"),
            ({"finish_reason": "length"}, "finish_reason=length"),
        ],
    )
    def test_other_provider_truncation(
        self, metadata: dict[str, Any], reason: str
    ) -> None:
        message = AIMessage(content="cut", response_metadata=metadata)
        assert inspect_response(message) == ResponseOutcome("truncated", reason)

    def test_a_missed_schema_stops_and_may_be_sent_again(self) -> None:
        message = AIMessage(
            content='{"transcription": "x"}',
            response_metadata={"stop_reason": "schema_enforcement_failed"},
        )
        outcome = inspect_response(message)
        assert outcome.kind == "schema_failed"
        assert outcome.stops_page and outcome.retryable
        assert not inspect_response(_truncated_message()).retryable

    def test_include_raw_dict_unwraps_raw_message(self) -> None:
        wrapped = {"raw": _filtered_message(), "parsed": None, "parsing_error": None}
        assert inspect_response(wrapped).kind == "content_filter"

    def test_include_raw_dict_with_refusal_parsing_error(self) -> None:
        wrapped = {
            "raw": AIMessage(content=""),
            "parsed": None,
            "parsing_error": OpenAIRefusalError("Refused for policy reasons."),
        }
        outcome = inspect_response(wrapped)
        assert outcome == ResponseOutcome("refusal", "Refused for policy reasons.")

    def test_other_parsing_error_is_ok(self) -> None:
        wrapped = {
            "raw": AIMessage(content="{"),
            "parsed": None,
            "parsing_error": ValueError("bad json"),
        }
        assert inspect_response(wrapped).kind == "ok"

    def test_refusal_content_block(self) -> None:
        message = AIMessage(content=[{"type": "refusal", "refusal": "Not allowed."}])
        assert inspect_response(message) == ResponseOutcome("refusal", "Not allowed.")

    def test_chat_completions_content_filter(self) -> None:
        message = AIMessage(
            content="", response_metadata={"finish_reason": "content_filter"}
        )
        outcome = inspect_response(message)
        assert outcome == ResponseOutcome(
            "content_filter", "finish_reason=content_filter"
        )

    @pytest.mark.parametrize("response", [MagicMock(), None, "text", {"x": 1}])
    def test_foreign_shapes_are_ok(self, response: Any) -> None:
        assert inspect_response(response).kind == "ok"


@pytest.mark.parametrize(
    ("feedback", "expected"),
    [
        (
            {"prompt_feedback": {"block_reason": "PROHIBITED_CONTENT"}},
            ResponseOutcome(
                "content_filter", "prompt_feedback.block_reason=PROHIBITED_CONTENT"
            ),
        ),
        (
            {"promptFeedback": {"blockReason": "SAFETY"}},
            ResponseOutcome("content_filter", "prompt_feedback.block_reason=SAFETY"),
        ),
        ({"prompt_feedback": {"block_reason": 0}}, ResponseOutcome("ok")),
        (
            {"prompt_feedback": {"block_reason": "BLOCKED_REASON_UNSPECIFIED"}},
            ResponseOutcome("ok"),
        ),
        ({"prompt_feedback": None}, ResponseOutcome("ok")),
    ],
)
def test_a_prompt_gemini_blocked_is_a_content_filter(
    feedback: dict[str, Any], expected: ResponseOutcome
) -> None:
    assert outcome_of(feedback) == expected
