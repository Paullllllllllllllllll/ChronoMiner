"""Provider request options: output limits, service tiers, samplers and thinking.

The tools share the mechanics and tables here and inject their own policy.
:class:`OutputLimits` decides the output limit sent: a known family's limit,
the documented limit of an OpenRouter model the capability facts list, the
conservative limit of an unmatched Anthropic model, a routed default for
other providers, and a clamp for the providers a tool names.
:class:`RequestRules` holds a tool's choices. The functions build the parts
of a request that :mod:`.provider_requests` assembles for synchronous calls
and batch bodies alike: the OpenAI and batch service tiers, the reasoning
effort a model documents, the OpenAI prompt-cache parameter, Anthropic's
effort level and thinking block, Gemini's thinking level (Gemini 3) or
budget (Gemini 2) and OpenRouter's reasoning object.

The capability table decides what an OpenAI request carries: ``flex`` only
for the models OpenAI lists for Flex processing (:func:`openai_service_tier`),
a reasoning effort the model documents (:func:`clamp_effort`) and the
prompt-cache parameter the model takes (:func:`openai_prompt_cache`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .capabilities import UNKNOWN, Capabilities
from .capability_table import OUTPUT_LIMIT_FAMILIES

__all__ = [
    "ANSWER_RESERVE",
    "ANTHROPIC_BUDGETS",
    "ANTHROPIC_DEFAULT_BUDGET",
    "ANTHROPIC_EFFORTS",
    "ANTHROPIC_EFFORT_LEVELS",
    "ANTHROPIC_EFFORT_ORDER",
    "BATCH_SERVICE_TIERS",
    "EFFORT_ORDER",
    "GOOGLE_BUDGET_CAP",
    "GOOGLE_BUDGET_RATIOS",
    "GOOGLE_LEVELS",
    "LIMITED_PROVIDERS",
    "OPENROUTER_BUDGET_CAP",
    "OPENROUTER_DEFAULT_RATIO",
    "OPENROUTER_RATIOS",
    "PROMPT_CACHE_TTL",
    "ROUTED_LIMIT",
    "SAMPLERS",
    "THINKING_FLOOR",
    "OutputLimits",
    "RequestRules",
    "anthropic_effort",
    "anthropic_thinking",
    "batch_service_tier",
    "clamp_effort",
    "disabled_params",
    "google_thinking_budget",
    "google_thinking_level",
    "openai_prompt_cache",
    "openai_service_tier",
    "openrouter_reasoning",
]

logger = logging.getLogger(__name__)

ROUTED_LIMIT = 128000
"""Output limit sent to OpenRouter and custom endpoints when none is set."""
LIMITED_PROVIDERS = frozenset({"openai", "anthropic", "google"})
"""Providers whose unset output limit takes the model family's limit."""
BATCH_SERVICE_TIERS = frozenset({"auto", "default", "priority"})
"""The service tiers a batch body carries; ``flex`` becomes ``auto``."""
SAMPLERS = ("temperature", "top_p", "frequency_penalty", "presence_penalty")
THINKING_FLOOR = 1024
"""The smallest thinking budget sent."""
ANSWER_RESERVE = 256
"""Tokens of the output limit a thinking budget leaves for the answer."""
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Every reasoning effort and thinking level, lowest first."""
PROMPT_CACHE_TTL = "30m"
"""The ``prompt_cache_options.ttl`` of GPT-5.6 and later, its only value."""

_logged: set[tuple[str, str, str]] = set()

ANTHROPIC_EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")
ANTHROPIC_EFFORTS: Mapping[str, str] = MappingProxyType(
    {
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }
)
"""Anthropic's ``output_config.effort`` level for each reasoning effort.

The Messages API takes low, medium, high, xhigh and max
(``anthropic.types.OutputConfigParam``); minimal takes low, the lowest
level, and none sends no effort, except to :data:`ANTHROPIC_ALWAYS_THINKS`.
"""
ANTHROPIC_EFFORT_LEVELS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "claude-opus-4.6": ("low", "medium", "high", "max"),
        "claude-sonnet-4.6": ("low", "medium", "high", "max"),
        **dict.fromkeys(
            (
                "claude-opus-4.7",
                "claude-opus-4.8",
                "claude-opus-5",
                "claude-fable-5",
                "claude-mythos-5",
                "claude-sonnet-5",
                "claude-opus-5.5",
                "claude-opus-5.6",
                "claude-sonnet-5.5",
                "claude-sonnet-5.6",
                "claude-haiku-5.5",
            ),
            ANTHROPIC_EFFORT_ORDER,
        ),
    }
)
"""The effort levels of each Claude family that takes ``output_config.effort``.

A level a family lacks steps down to the next lower level it has; families
not listed send no effort.
"""
ANTHROPIC_THINKING_OFF: Mapping[str, str] = MappingProxyType(
    {
        "claude-haiku-5.5": "disabled",
        "claude-opus-5": "disabled",
        "claude-sonnet-5": "disabled",
        "claude-sonnet-5.5": "between_tools",
    }
)
"""The ``thinking.type`` that turns thinking off, for the Claude families that
think by default and allow it
(platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration)."""
ANTHROPIC_ALWAYS_THINKS = frozenset(
    {
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5.5",
        "claude-opus-5.6",
        "claude-sonnet-5.6",
    }
)
"""The Claude families that reject every value that turns thinking off; effort
none sends them the lowest effort."""
ANTHROPIC_BUDGETS: Mapping[str, int] = MappingProxyType(
    {
        "minimal": 1024,
        "low": 1024,
        "medium": 4096,
        "high": 16384,
        "xhigh": 24576,
        "max": 32768,
    }
)
"""The thinking budget of each effort on Claude models without adaptive thinking.

:func:`anthropic_thinking` keeps the budget below the output limit."""
ANTHROPIC_DEFAULT_BUDGET = 4096

GOOGLE_LEVELS: Mapping[str, str] = MappingProxyType(
    {
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "xhigh",
    }
)
"""Gemini's ``thinking_level`` for each reasoning effort (Gemini 3 and later).

``xhigh`` goes only to the models that document it; the others take ``high``.
"""
GOOGLE_BUDGET_RATIOS: Mapping[str, float] = MappingProxyType(
    {
        "minimal": 0.10,
        "low": 0.10,
        "medium": 0.25,
        "high": 0.50,
        "xhigh": 0.50,
        "max": 0.50,
    }
)
"""Share of the output limit a Gemini 2 thinking budget takes, per effort."""
GOOGLE_BUDGET_CAP = 24576
"""The largest thinking budget Gemini 2.5 Flash-Lite accepts."""

OPENROUTER_RATIOS: Mapping[str, float] = MappingProxyType(
    {
        "max": 1.0,
        "xhigh": 0.95,
        "high": 0.80,
        "medium": 0.50,
        "low": 0.20,
        "minimal": 0.10,
        "none": 0.0,
    }
)
"""Share of the output limit an OpenRouter reasoning budget takes, per effort."""
OPENROUTER_DEFAULT_RATIO = 0.50
OPENROUTER_BUDGET_CAP = 32000


@dataclass(frozen=True)
class OutputLimits:
    """How a tool decides the output limit of a request.

    *conservative* is the limit of an unmatched Anthropic model, which
    langchain-anthropic would otherwise send as 1024. A set limit is sent
    as given, clamped to a known family's limit on the providers in
    *clamped* and to the documented limit of an OpenRouter model the
    capability facts list (:data:`~.capability_table.OUTPUT_LIMIT_FAMILIES`).
    An unset limit takes a known family's limit on OpenAI, Anthropic and
    Google, such a documented limit on OpenRouter, and *routed* (None: no
    limit) elsewhere.
    """

    conservative: int
    clamped: frozenset[str] = frozenset()
    routed: int | None = None

    def resolve(
        self, provider: str, requested: int | None, caps: Capabilities
    ) -> int | None:
        """Return the output limit sent to *provider*, or None to send none."""
        known = caps.family != UNKNOWN and caps.provider_name == provider
        documented = (
            known
            and provider not in LIMITED_PROVIDERS
            and caps.family in OUTPUT_LIMIT_FAMILIES
        )
        if requested is not None:
            if known and (provider in self.clamped or documented):
                return min(requested, caps.max_output_tokens)
            return requested
        if documented:
            return caps.max_output_tokens
        if provider not in LIMITED_PROVIDERS:
            return self.routed
        if known:
            return caps.max_output_tokens
        if provider == "anthropic":
            return self.conservative
        return None


@dataclass(frozen=True)
class RequestRules:
    """A tool's choices for the requests of each provider.

    With *reasoning_only_service_tier* the OpenAI service tier is sent to
    reasoning models only.
    """

    limits: OutputLimits
    reasoning_only_service_tier: bool = False


def _log_once(key: tuple[str, str, str], message: str) -> None:
    """Log *message* with the parts of *key*, once per *key* and process."""
    if key in _logged:
        return
    _logged.add(key)
    logger.warning(message, *key)


def clamp_effort(effort: str, caps: Capabilities) -> str:
    """Return the reasoning effort or thinking level sent for *effort*.

    A level in ``caps.reasoning_efforts`` stays; another steps up to the next
    level the model documents, or down to its highest level when none lies
    above. A model without documented levels, or an effort outside
    :data:`EFFORT_ORDER`, keeps *effort*. Each substitution is logged once per
    model and effort.
    """
    levels = caps.reasoning_efforts
    if not levels or effort in levels or effort not in EFFORT_ORDER:
        return effort
    rank = EFFORT_ORDER.index(effort)
    ranked = sorted(levels, key=EFFORT_ORDER.index)
    sent = next(
        (level for level in ranked if EFFORT_ORDER.index(level) > rank), ranked[-1]
    )
    _log_once(
        (caps.model_name, effort, sent),
        "Model %s does not take reasoning effort %r; sending %r",
    )
    return sent


def openai_service_tier(tier: str | None, caps: Capabilities) -> str | None:
    """Return the service tier an OpenAI request carries, or None to send none.

    ``flex`` goes only to the models OpenAI lists for Flex processing
    (``caps.supports_flex_tier``); elsewhere no tier is sent, which is
    logged once per model.
    """
    if not tier:
        return None
    if tier == "flex" and not caps.supports_flex_tier:
        _log_once(
            (caps.model_name, tier, "no service tier"),
            "Model %s does not take service tier %r; sending %s",
        )
        return None
    return tier


def batch_service_tier(tier: str | None) -> str | None:
    """Return the service tier a batch body carries, or None to send none.

    The Batch API takes no ``flex``; it becomes ``auto``. Pass the tier of
    :func:`openai_service_tier`, so a model without Flex sends none.
    """
    if tier == "flex":
        return "auto"
    return tier if tier in BATCH_SERVICE_TIERS else None


def openai_prompt_cache(caps: Capabilities, retention: str | None) -> dict[str, Any]:
    """Return the prompt-cache parameter of an OpenAI request.

    With a configured *retention*, GPT-5.6 and later take
    ``prompt_cache_options.ttl`` (:data:`PROMPT_CACHE_TTL`), the models
    documented for extended retention ``prompt_cache_retention``, and every
    other model nothing.
    """
    if not retention:
        return {}
    if caps.prompt_cache_parameter == "prompt_cache_options":
        return {"prompt_cache_options": {"ttl": PROMPT_CACHE_TTL}}
    if caps.prompt_cache_parameter == "prompt_cache_retention":
        return {"prompt_cache_retention": retention}
    return {}


def disabled_params(caps: Capabilities) -> dict[str, None] | None:
    """Return the sampler parameters LangChain must drop for *caps*."""
    if not caps.supports_temperature:
        return dict.fromkeys(SAMPLERS)
    flags = {
        "top_p": caps.supports_top_p,
        "frequency_penalty": caps.supports_frequency_penalty,
        "presence_penalty": caps.supports_presence_penalty,
    }
    disabled = {name: None for name, supported in flags.items() if not supported}
    return disabled or None


def anthropic_effort(
    family: str,
    effort: str | None,
) -> str | None:
    """Return Anthropic's ``output_config.effort`` level, or None to send none.

    *effort* steps down to the next lower level *family* has. Effort none is
    the lowest level for a family that always thinks, which is logged once,
    and sends none elsewhere, as do families not listed.
    """
    if effort == "none" and family in ANTHROPIC_ALWAYS_THINKS:
        effort = ANTHROPIC_EFFORT_ORDER[0]
        _log_once(
            (family, "none", effort),
            "Model family %s does not take reasoning effort %r; sending %r",
        )
    wanted = ANTHROPIC_EFFORTS.get(effort) if effort is not None else None
    allowed = ANTHROPIC_EFFORT_LEVELS.get(family)
    if allowed is None or wanted is None:
        return None
    rank = ANTHROPIC_EFFORT_ORDER.index(wanted)
    lower = reversed(ANTHROPIC_EFFORT_ORDER[: rank + 1])
    return next((level for level in lower if level in allowed), None)


def anthropic_thinking(
    effort: str | None,
    caps: Capabilities,
    limit: int,
    *,
    model: str = "",
) -> dict[str, Any] | None:
    """Return Anthropic's ``thinking`` block, or None to send none.

    Adaptive-thinking models take ``{"type": "adaptive"}``; the other
    reasoning models the effort's budget below the output limit *limit*,
    leaving room for the answer. Effort none turns thinking off where a model
    thinks by default and allows it (:data:`ANTHROPIC_THINKING_OFF`) and sends
    none elsewhere, as do no effort and a model without thinking.
    """
    if effort == "none" and caps.family in ANTHROPIC_THINKING_OFF:
        return {"type": ANTHROPIC_THINKING_OFF[caps.family]}
    off = effort == "none" and caps.family not in ANTHROPIC_ALWAYS_THINKS
    if not caps.supports_reasoning_effort or not effort or off:
        return None
    if caps.uses_adaptive_thinking:
        return {"type": "adaptive"}
    upper = limit - ANSWER_RESERVE
    if upper < THINKING_FLOOR:
        logger.info(
            "No thinking for model %s: max_tokens=%d leaves no room for a "
            "thinking budget and an answer",
            model or caps.model_name,
            limit,
        )
        return None
    budget = ANTHROPIC_BUDGETS.get(effort, ANTHROPIC_DEFAULT_BUDGET)
    return {"type": "enabled", "budget_tokens": min(budget, upper)}


def google_thinking_level(effort: str, caps: Capabilities) -> str | None:
    """Return Gemini's ``thinking_level`` for *effort*, or None to send none.

    Gemini 2 models, models without a thinking-level control and efforts
    without a level send none; a level the model does not document becomes
    one it does (:func:`clamp_effort`).
    """
    level = GOOGLE_LEVELS.get(effort)
    if (
        caps.supports_reasoning_effort
        and level is not None
        and not caps.family.startswith("gemini-2")
    ):
        if level == "xhigh" and not caps.reasoning_efforts:
            return "high"
        return clamp_effort(level, caps)
    return None


def google_thinking_budget(
    effort: str,
    caps: Capabilities,
    limit: int | None,
) -> int | None:
    """Return the ``thinking_budget`` of a Gemini 2 model, or None to send none.

    The budget is the effort's share of the output limit *limit*, at least
    :data:`THINKING_FLOOR`, at most :data:`GOOGLE_BUDGET_CAP` and below the
    limit. Effort none, an unknown limit or a limit without room for the floor
    send none.
    """
    ratio = GOOGLE_BUDGET_RATIOS.get(effort)
    if (
        not caps.supports_reasoning_effort
        or not caps.family.startswith("gemini-2")
        or ratio is None
        or limit is None
    ):
        return None
    budget = max(THINKING_FLOOR, min(int(limit * ratio), GOOGLE_BUDGET_CAP))
    budget = min(budget, limit - 1)
    return budget if budget >= THINKING_FLOOR else None


def _openrouter_budget(limit: int, effort: str) -> int:
    """Return the reasoning token budget, or 0 to keep effort-based reasoning."""
    ratio = OPENROUTER_RATIOS.get(effort.strip().lower(), OPENROUTER_DEFAULT_RATIO)
    upper = max(0, limit - ANSWER_RESERVE)
    if ratio <= 0 or upper < THINKING_FLOOR:
        return 0
    budget = min(int(limit * ratio), OPENROUTER_BUDGET_CAP, upper)
    return min(max(budget, THINKING_FLOOR), upper)


def openrouter_reasoning(
    model_name: str, effort: str, caps: Capabilities, limit: int | None
) -> dict[str, Any] | None:
    """Return OpenRouter's unified ``reasoning`` object, or None.

    A model with documented levels gets the effort clamped to one of them.
    Without documented levels, Anthropic and Gemini models get a token budget
    when the output limit is known, and DeepSeek models are switched on or
    off.
    """
    if not caps.supports_reasoning_effort:
        return None
    effort = clamp_effort(effort.strip().lower(), caps) if effort else ""
    payload: dict[str, Any] = {"effort": effort} if effort else {}
    if caps.reasoning_efforts:
        return payload or None
    name = model_name.lower().strip()
    budgeted = any(part in name for part in ("anthropic/", "claude", "gemini"))
    if payload and budgeted and limit is not None:
        budget = _openrouter_budget(limit, effort)
        if budget > 0:
            payload = {"max_tokens": budget}
    if payload and "deepseek" in name:
        level = str(payload.pop("effort", None) or "medium").lower().strip()
        payload["enabled"] = level != "none"
    return payload or None
