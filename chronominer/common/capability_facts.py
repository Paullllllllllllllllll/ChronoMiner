"""The settled vendor facts that :mod:`.capability_table` applies to its base.

The base is the family table the tools share. Two lists change it, each record
naming its source (the lab's page, read on the date the record states):

- :data:`STRUCTURE` adds, drops or re-matches rules, so that every id below
  resolves to a rule of its own. A new rule copies the rule that resolves
  *like*, or starts empty.
- :data:`FACTS` sets one field to one value in the rule that resolves each id.

A third list, :data:`ROUTED_FACTS`, corrects the stored copy of OpenRouter's
catalog (:mod:`.openrouter_catalog`) for exact ids.

Models a vendor marks as deprecated, retired or shut down have no records and
resolve to no rule. Structure records apply first, in order, then the facts.
An id names a model as a user would; the record changes the whole rule that
resolves it. A later change in the vendors' documentation is a one-line edit
here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "FACTS",
    "ROUTED_FACTS",
    "STRUCTURE",
    "AddRule",
    "DropRule",
    "Fact",
    "Rematch",
]


@dataclass(frozen=True)
class AddRule:
    """Insert a rule *family* before the rule that resolves *before*.

    The new rule copies the rule that resolves *like* (fields, provider,
    predicate), or starts with no fields; the given matchers replace the
    copied ones.
    """

    family: str
    before: str
    source: str
    like: str | None = None
    prefixes: tuple[str, ...] = ()
    contains: tuple[str, ...] = ()
    exact: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class DropRule:
    """Remove the rule that resolves *id*."""

    id: str
    source: str


@dataclass(frozen=True)
class Rematch:
    """Replace the matchers of the rule that resolves *id*; None keeps one."""

    id: str
    source: str
    prefixes: tuple[str, ...] | None = None
    exact: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Fact:
    """*field* takes *value* in the rule that resolves each id of *ids*."""

    ids: tuple[str, ...]
    field: str
    value: Any
    source: str


_OA = "developers.openai.com/api/docs/"
_AN = "platform.claude.com/docs/en/"
_GG = "ai.google.dev/gemini-api/docs/"
_OR = "openrouter.ai/api/v1/models, entry "
_ZAI = "docs.z.ai/guides/vlm/"
_ZAI_LLM = "docs.z.ai/guides/llm/"

_NONE_TO_MAX = ("none", "low", "medium", "high", "xhigh", "max")
_LOW_TO_MAX = ("low", "medium", "high", "xhigh", "max")
_NONE_TO_XHIGH = ("none", "low", "medium", "high", "xhigh")
_MINIMAL_TO_HIGH = ("minimal", "low", "medium", "high")
_MINIMAL_TO_XHIGH = ("minimal", "low", "medium", "high", "xhigh")
_LOW_TO_XHIGH = ("low", "medium", "high", "xhigh")
_PRO = ("medium", "high", "xhigh")
_LOW_TO_HIGH = ("low", "medium", "high")
_LOW_HIGH_MAX = ("low", "high", "max")

_GEMINI4 = ("gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen")
_GPT62 = ("gpt-6.2-sol", "gpt-6.2-astra")
_GPT63 = ("gpt-6.3-astra",)
_GPT60_61 = (
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
)
_GPT6 = (*_GPT60_61, *_GPT62, *_GPT63)
_GPT6_FIELDS = (
    "gpt-6-astra-healthcare",
    "gpt-6.1-sol-healthcare",
    "gpt-6.1-terra-healthcare",
    "gpt-6-luna-healthcare",
)
_CYBER = ("gpt-5.6-cyber", "gpt-6-cyber", "gpt-6.2-cyber")
_GPT56 = ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.6")
_NO_SAMPLERS_CLAUDE = (
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-sonnet-5",
    "claude-opus-5-5",
    "claude-opus-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
)
_GLM_DIRECT = (
    "glm-5.4",
    "glm-5.3-flash",
    "glm-5.3-flashx",
    "glm-5v-turbo",
    "glm-4.6v",
    "glm-4.5v",
)
_GLM_ROUTED = (
    "z-ai/glm-5.3-flash",
    "z-ai/glm-5v-turbo",
    "z-ai/glm-4.6v",
    "z-ai/glm-4.5v",
)

STRUCTURE: tuple[AddRule | DropRule | Rematch, ...] = (
    # OpenAI
    AddRule(
        "speech-output",
        "gpt-6.1-sol",
        _OA + "models/gpt-4o-mini-tts: text input, audio output; "
        "ai.google.dev/gemini-api/docs/speech-generation: the same for Gemini TTS",
        contains=("-tts",),
        exclude=("gpt-4o",),
    ),
    AddRule(
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        _OA + "models/gpt-6.1-terra: text and image input, structured outputs",
        like="gpt-6.1-sol",
        prefixes=("gpt-6.1-terra",),
    ),
    AddRule(
        "gpt-6.2-sol",
        "gpt-6.1-sol",
        _OA + "models/gpt-6.2-sol: text and image input, structured outputs",
        like="gpt-6.1-sol",
        prefixes=("gpt-6.2-sol",),
    ),
    AddRule(
        "gpt-6.2-astra",
        "gpt-6-astra",
        _OA + "models/gpt-6.2-astra: text and image input, structured outputs",
        like="gpt-6-astra",
        prefixes=("gpt-6.2-astra",),
    ),
    AddRule(
        "gpt-6.3-astra",
        "gpt-6-astra",
        _OA + "models/gpt-6.3-astra: text and image input, structured outputs",
        like="gpt-6-astra",
        prefixes=("gpt-6.3-astra",),
    ),
    *(
        AddRule(
            family,
            family.removesuffix("-healthcare"),
            _OA + "pricing: Healthcare and Legal model configurations, no Flex row",
            like=family.removesuffix("-healthcare"),
            prefixes=(family, family.replace("-healthcare", "-law")),
        )
        for family in _GPT6_FIELDS
    ),
    AddRule(
        "gpt-5.6-cyber",
        "gpt-5.6",
        _OA + "models/gpt-5.6-cyber: text and image input, no Flex price",
        like="gpt-5.5-pro",
        prefixes=("gpt-5.6-cyber",),
    ),
    *(
        AddRule(
            family,
            "gpt-6-astra",
            _OA + f"models/{family}: structured outputs, no Flex price",
            like="gpt-5.5-pro",
            prefixes=(family,),
        )
        for family in ("gpt-6-cyber", "gpt-6.2-cyber")
    ),
    AddRule(
        "gpt-5.2-pro",
        "gpt-5.2",
        _OA + "models/gpt-5.2-pro: Structured outputs / Not supported",
        like="gpt-5.2",
        prefixes=("gpt-5.2-pro",),
    ),
    # Anthropic
    AddRule(
        "claude-mythos-5",
        "claude-fable-5",
        _AN + "models/overview: Mythos 5, 5.1 and 5.2 share Fable's capabilities",
        like="claude-fable-5",
        prefixes=("claude-mythos-5",),
    ),
    *(
        AddRule(
            f"{family}.6",
            family,
            _AN + "build-with-claude/thinking/reference/configuration: "
            f"{family}.6 rejects disabled thinking",
            like=family,
            prefixes=(f"{family}-6", f"{family}.6"),
        )
        for family in ("claude-opus-5", "claude-sonnet-5")
    ),
    # Google
    DropRule("gemma-3-27b-it", _GG + "gemma: the API serves only two Gemma 4 ids"),
    AddRule(
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        _GG + "models/gemini-3.8-flash: Thinking / Supported (low, medium, high)",
        like="gemini-3.7-flash",
        prefixes=("gemini-3.8-flash", "gemini-3-8-flash"),
    ),
    *(
        AddRule(
            family,
            "gemini-3.8-flash",
            _GG + f"models/{family}: Thinking, Structured outputs, Audio input",
            like="gemini-3.8-flash",
            prefixes=(family,),
        )
        for family in _GEMINI4
    ),
    AddRule(
        "gemini-helium",
        "gemini-3.8-flash",
        _GG + "models/gemini-helium: Thinking, Structured outputs, Audio input",
        like="gemini-3.8-flash",
        prefixes=("gemini-helium", "gemini-4-helium"),
    ),
    AddRule(
        "gemini-latest",
        "gemini-3.8-flash",
        _GG + "models: a -latest alias moves with every release",
        like="gemini-3.8-flash",
        exact=("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"),
    ),
    AddRule(
        "gemini-robotics-er-2",
        "gemini-3.8-flash",
        _GG + "models/gemini-robotics-er-2-preview: Thinking / Supported",
        like="gemini-3.8-flash",
        prefixes=("gemini-robotics-er-2",),
    ),
    *(
        AddRule(
            family,
            "gemini-3.8-flash",
            _GG + f"models/{family}: audio input, text output, no thinking",
            exact=(family,),
        )
        for family in ("gemini-3.5-transcribe", "gemini-transcribe-1")
    ),
    AddRule(
        "gemini-image-output",
        "gemini-3.8-flash",
        _GG + "models/gemini-nano-banana-3: Structured outputs / Not supported",
        like="gemini-3.1-flash-image",
        prefixes=("gemini-nano-banana", "nano-banana", "gemini-3.1-flash-lite-image"),
    ),
    AddRule(
        "gemini-2.5-flash-image",
        "gemini-3.8-flash",
        _GG + "models/gemini-2.5-flash-image: Thinking / Not supported",
        like="gemini-3.1-flash-image",
        prefixes=("gemini-2.5-flash-image",),
    ),
    AddRule(
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        _GG + "models/gemini-3.5-flash-lite: Thinking, Structured outputs",
        like="gemini-3.6-flash",
        prefixes=("gemini-3.5-flash-lite", "gemini-3-5-flash-lite"),
    ),
    Rematch(
        "gemini-3.1-pro-preview",
        _GG + "models/gemini-3.1-pro-preview: Input token limit 1,048,576",
        prefixes=("gemini-3.1-pro", "gemini-3-1-pro"),
    ),
    # Z.ai GLM, called directly
    *(
        AddRule(
            family, "deepseek/deepseek-r1", _ZAI + family + ".md", prefixes=(family,)
        )
        for family in ("glm-5.3-flashx", "glm-5v-turbo", "glm-4.6v", "glm-4.5v")
    ),
    AddRule(
        "glm-5.3-flash",
        "deepseek/deepseek-r1",
        _ZAI + "glm-5.3-flash.md (glm-5.3-flash:batch is not documented)",
        prefixes=("glm-5.3-flash-",),
        exact=("glm-5.3-flash",),
    ),
    *(
        AddRule(
            family,
            "deepseek/deepseek-r1",
            _ZAI_LLM + family + ".md",
            exact=(family,),
        )
        for family in ("glm-5.4", "glm-5.3")
    ),
    # OpenRouter
    *(
        AddRule(
            family,
            "deepseek/deepseek-r1",
            _OR + "z-ai/" + family,
            like="vendor/model",
            contains=(family,),
            exclude=(":batch", "flashx"),
        )
        for family in ("glm-5.3-flash", "glm-5v-turbo", "glm-4.6v", "glm-4.5v")
    ),
    DropRule("openai/gpt-5.3-chat", _OR + "list: no openai/gpt-5.3-chat entry"),
    Rematch(
        "openai/gpt-5",
        _OR + "list: no openai/gpt-5.3-chat entry",
        exclude=("gpt-5.3-chat",),
    ),
    AddRule(
        "openrouter-gpt6",
        "openai/gpt-5",
        _OR + "openai/gpt-6-luna: reasoning, reasoning_effort; no temperature",
        like="vendor/model",
        contains=("/gpt-6",),
    ),
    Rematch(
        "openai/o3-mini",
        _OR + "openai/o4-mini: input_modalities image, text, file",
        exclude=("/o4-mini",),
    ),
    AddRule(
        "openrouter-gpt-4o",
        "vendor/model",
        _OR + "openai/gpt-4o: frequency_penalty, presence_penalty",
        like="vendor/model",
        contains=("/gpt-4o",),
    ),
    AddRule(
        "openrouter-claude-no-samplers",
        "anthropic/claude-opus-5.5",
        _OR + "anthropic/claude-opus-5.5: parameters without temperature, top_p",
        like="anthropic/claude-opus-5.5",
        contains=(
            "claude-opus-5.5",
            "claude-opus-5-5",
            "claude-haiku-5.5",
            "claude-haiku-5-5",
        ),
    ),
    AddRule(
        "openrouter-qwen-vl",
        "qwen/qwen3-vl-235b-a22b-instruct",
        _OR + "qwen/qwen3-vl-235b-a22b-instruct: ctx 262144, no reasoning",
        like="qwen/qwen3-vl-235b-a22b-instruct",
        contains=("qwen3-vl-235b-a22b-instruct",),
    ),
    AddRule(
        "openrouter-qwen3.5-flash",
        "qwen/qwen3.5-flash-02-23",
        _OR + "qwen/qwen3.5-flash-02-23: ctx 1000000, max out 65536",
        like="qwen/qwen3.5-flash-02-23",
        contains=("qwen3.5-flash",),
    ),
)
"""Rules added, dropped or re-matched, in the order they apply."""

FACTS: tuple[Fact, ...] = (
    # OpenAI cyber models
    Fact(
        ("gpt-5.6-cyber",),
        "max_context_tokens",
        400000,
        _OA + "models/gpt-5.6-cyber: 400,000 context window",
    ),
    *(
        Fact(
            ("gpt-6.2-cyber",),
            field,
            False,
            _OA + "models/gpt-6.2-cyber: Input modalities: text",
        )
        for field in ("supports_vision", "supports_image_detail")
    ),
    # OpenAI chat-latest states no sampling
    Fact(
        ("chat-latest",),
        "supports_temperature",
        False,
        _OA + "models/chat-latest: no sampling stated (undocumented: omit)",
    ),
    Fact(
        ("chat-latest",),
        "supports_top_p",
        False,
        _OA + "models/chat-latest: no sampling stated (undocumented: omit)",
    ),
    # OpenAI structured outputs
    Fact(
        ("gpt-5.2-pro", "gpt-5.4-pro"),
        "supports_structured_output",
        False,
        _OA + "models/gpt-5.4-pro: Structured outputs / Not supported",
    ),
    Fact(
        ("gpt-5.2-pro", "gpt-5.4-pro"),
        "supports_json_mode",
        False,
        _OA + "models/gpt-5.2-pro: Structured outputs / Not supported",
    ),
    # OpenAI verbosity on the GPT-5 and GPT-6 reasoning models
    Fact(
        (
            *_GPT6,
            *_GPT6_FIELDS,
            *_GPT56,
            "gpt-5.5",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.2",
        ),
        "supports_text_verbosity",
        True,
        _OA + "reference/responses/create: verbosity low, medium, high",
    ),
    # OpenAI image detail
    Fact(
        ("gpt-5.4-mini",),
        "supports_original_image_detail",
        True,
        _OA + "guides/images-vision: gpt-5.4-mini: original, 10,000 patches",
    ),
    # OpenAI reasoning efforts
    Fact(
        ("gpt-6-astra", "gpt-6.1-sol", *_GPT6_FIELDS[:2]),
        "reasoning_efforts",
        _LOW_TO_MAX,
        _OA + "guides/reasoning: no none on Astra; no none or minimal on 6.1 Sol",
    ),
    Fact(
        _GPT62,
        "reasoning_efforts",
        _LOW_TO_MAX,
        _OA + "models/gpt-6.2-sol, -astra: no none; levels as 6.1 Sol and 6 Astra",
    ),
    Fact(
        _GPT63,
        "reasoning_efforts",
        _LOW_TO_MAX,
        _OA + "models/gpt-6.3-astra: low, medium, high, xhigh, or max",
    ),
    Fact(
        ("gpt-6-luna", "gpt-6-luna-healthcare", "gpt-6-sol", *_GPT56),
        "reasoning_efforts",
        _NONE_TO_MAX,
        _OA + "models/gpt-6-luna: none, low, medium (default), high, xhigh, max",
    ),
    Fact(
        ("gpt-6.1-terra", "gpt-6.1-terra-healthcare"),
        "reasoning_efforts",
        _NONE_TO_MAX,
        _OA + "models/gpt-6.1-terra: none, low, medium (default), high, xhigh, max",
    ),
    Fact(
        ("gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.2"),
        "reasoning_efforts",
        _NONE_TO_XHIGH,
        _OA + "models/gpt-5.5: none, low, medium (default), high and xhigh",
    ),
    Fact(
        ("gpt-5.5-pro", "gpt-5.4-pro", "gpt-5.2-pro"),
        "reasoning_efforts",
        _PRO,
        _OA + "models/gpt-5.5-pro: medium, high (default) and xhigh",
    ),
    # OpenAI Flex processing; gpt-6.2 has no Flex price and the API refuses
    # service_tier=flex for it (25.11.2026). guides/flex-processing: no Flex
    # for models after gpt-6.2 (20.12.2026).
    Fact(
        (
            *_GPT60_61,
            *_GPT56,
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.4-pro",
            "gpt-5.2",
        ),
        "supports_flex_tier",
        True,
        _OA + "guides/flex-processing: models with a Flex price on the pricing page",
    ),
    # OpenAI prompt caching
    Fact(
        (*_GPT6, *_GPT6_FIELDS[2:], *_GPT56, *_CYBER),
        "prompt_cache_parameter",
        "prompt_cache_options",
        _OA + "guides/prompt-caching: GPT-5.6 and later use prompt_cache_options.ttl",
    ),
    Fact(
        (
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.2",
        ),
        "prompt_cache_parameter",
        "prompt_cache_retention",
        _OA + "guides/prompt-caching: extended retention is supported by ...",
    ),
    # Anthropic
    Fact(
        _NO_SAMPLERS_CLAUDE,
        "supports_temperature",
        False,
        _AN + "build-with-claude/thinking: temperature with thinking returns 400",
    ),
    # Google
    Fact(
        ("gemini-2.5-flash-lite",),
        "is_reasoning_model",
        True,
        _GG + "models/gemini-2.5-flash-lite: Thinking / Supported",
    ),
    Fact(
        ("gemini-2.5-flash-lite",),
        "supports_reasoning_effort",
        True,
        _GG + "thinking: thinkingBudget 512 to 24576, off by default",
    ),
    Fact(
        ("gemini-3.1-pro",),
        "max_context_tokens",
        1048576,
        _GG + "models/gemini-3.1-pro-preview: Input token limit 1,048,576",
    ),
    Fact(
        (
            "gemini-3.1-pro",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
        ),
        "reasoning_efforts",
        _LOW_TO_HIGH,
        _GG + "gemini-3: minimal not supported on 3.1 Pro; 3.8 Flash: low-high",
    ),
    Fact(
        ("gemini-4-carbon",),
        "reasoning_efforts",
        _LOW_TO_HIGH,
        _GG + "models/gemini-4-carbon: Thinking / Supported (low, medium, high)",
    ),
    Fact(
        ("gemini-4-neon", "gemini-4-hydrogen"),
        "reasoning_efforts",
        _LOW_TO_XHIGH,
        _GG + "models/gemini-4-neon: Thinking / Supported (low, medium, high, xhigh)",
    ),
    Fact(
        (
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-helium",
            "gemini-flash-latest",
        ),
        "max_context_tokens",
        1048576,
        _GG + "models/gemini-3.8-flash: Input token limit 1,048,576",
    ),
    Fact(
        ("gemini-helium",),
        "reasoning_efforts",
        _MINIMAL_TO_XHIGH,
        _GG + "thinking: gemini-helium: minimal, low, medium, high, xhigh",
    ),
    Fact(
        ("gemini-flash-latest",),
        "reasoning_efforts",
        _LOW_TO_HIGH,
        _GG + "thinking: the levels every model behind a -latest alias takes",
    ),
    Fact(
        (
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3-flash",
            "gemini-robotics-er-2",
        ),
        "reasoning_efforts",
        _MINIMAL_TO_HIGH,
        _GG + "thinking: minimal, low, medium, high on these models",
    ),
    Fact(
        ("gemini-robotics-er-2",),
        "max_context_tokens",
        131072,
        _GG + "models/gemini-robotics-er-2-preview: Input token limit 131,072",
    ),
    *(
        Fact(
            ("gemini-3.5-transcribe", "gemini-transcribe-1"),
            field,
            False,
            _GG + "models/gemini-transcribe-1: no sampling stated (undocumented: omit)",
        )
        for field in ("supports_temperature", "supports_top_p")
    ),
    Fact(
        ("gemini-3.5-transcribe",),
        "max_context_tokens",
        98304,
        "Gemini API model list: inputTokenLimit 98,304",
    ),
    Fact(
        ("gemini-3.5-transcribe",),
        "max_output_tokens",
        32768,
        "Gemini API model list: outputTokenLimit 32,768",
    ),
    Fact(
        ("gemini-transcribe-1",),
        "max_context_tokens",
        1048576,
        "Gemini API model list: inputTokenLimit 1,048,576",
    ),
    Fact(
        ("gemini-transcribe-1",),
        "max_output_tokens",
        262144,
        "Gemini API model list: outputTokenLimit 262,144",
    ),
    Fact(
        ("gemini-2.5-flash-image",),
        "max_context_tokens",
        32768,
        _GG + "models/gemini-2.5-flash-image: Input token limit 32,768",
    ),
    Fact(
        _GEMINI4,
        "max_context_tokens",
        1048576,
        _GG + "models/gemini-4-carbon: Context window 1,048,576 (unified)",
    ),
    Fact(
        ("gemini-4-carbon",),
        "max_output_tokens",
        32768,
        _GG + "long-decode: above 32,768 a non-streaming REST call returns 400",
    ),
    Fact(
        ("gemini-3.1-flash-lite",),
        "reasoning_efforts",
        _MINIMAL_TO_HIGH,
        "docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/"
        "3-1-flash-lite: thinking levels minimal, low, medium, or high",
    ),
    Fact(
        ("gemini-3.5-flash",),
        "supports_temperature",
        False,
        _GG + "models/gemini-3.5-flash: routed to gemini-3.6-flash",
    ),
    Fact(
        ("gemini-3.5-flash",),
        "supports_top_p",
        False,
        _GG + "models/gemini-3.5-flash: routed to gemini-3.6-flash",
    ),
    *(
        Fact(
            ("gemini-3-pro-image", "gemini-3.1-flash-image"),
            field,
            value,
            _GG + "models/gemini-3-pro-image: Structured outputs / Not supported",
        )
        for field, value in (
            ("supports_structured_output", False),
            ("supports_json_mode", False),
            ("is_reasoning_model", True),
        )
    ),
    *(
        Fact(
            ("gemini-nano-banana-3", "gemini-2.5-flash-image"),
            field,
            False,
            _GG + "models/gemini-nano-banana-3: Structured outputs / Not supported",
        )
        for field in ("supports_structured_output", "supports_json_mode")
    ),
    Fact(
        ("gemini-nano-banana-3",),
        "is_reasoning_model",
        True,
        _GG + "models/gemini-nano-banana-3: Thinking / Supported",
    ),
    Fact(
        ("gemini-3.1-flash-image",),
        "max_context_tokens",
        131072,
        _GG + "models/gemini-3.1-flash-image: Input token limit 131,072",
    ),
    *(
        Fact(
            ("gemma-4-31b-it", "gemma-4-26b-a4b-it"),
            field,
            value,
            _GG + "gemma/docs/core/gemma_on_gemini_api (undocumented: off)",
        )
        for field, value in (
            ("supports_structured_output", False),
            ("supports_json_mode", False),
            ("supports_media_resolution", False),
        )
    ),
    Fact(
        ("gemma-4-31b-it", "gemma-4-26b-a4b-it"),
        "reasoning_efforts",
        ("minimal", "high"),
        _GG + "gemma_on_gemini_api: thinking level high (on) or minimal (off)",
    ),
    Fact(
        ("gemma-4-31b-it", "gemma-4-26b-a4b-it"),
        "max_output_tokens",
        32768,
        "Gemini API model list: outputTokenLimit 32,768",
    ),
    # Z.ai GLM, called directly and through OpenRouter
    *(
        Fact(("glm-5.3",), field, True, _ZAI_LLM + "glm-5.3.md: text input")
        for field in ("supports_json_mode", "is_reasoning_model")
    ),
    *(
        Fact((*_GLM_DIRECT, *_GLM_ROUTED), field, True, _ZAI + "glm-5.3-flash.md")
        for field in ("supports_vision", "supports_json_mode", "is_reasoning_model")
    ),
    Fact(
        ("glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "z-ai/glm-5.3-flash"),
        "supports_reasoning_effort",
        True,
        _ZAI + "glm-5.3-flash.md: reasoning_effort: max recommended",
    ),
    Fact(
        ("glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "z-ai/glm-5.3-flash"),
        "reasoning_efforts",
        _LOW_HIGH_MAX,
        "docs.z.ai/api-reference/llm/chat-completion: only low, high and max",
    ),
    Fact(
        ("glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "z-ai/glm-5.3-flash"),
        "max_context_tokens",
        1048576,
        _ZAI + "glm-5.3-flash.md: Context Length 1M",
    ),
    Fact(
        ("glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "z-ai/glm-5.3-flash"),
        "max_output_tokens",
        131072,
        _ZAI + "glm-5.3-flash.md: Maximum Output Tokens 128K",
    ),
    Fact(
        ("glm-5v-turbo", "z-ai/glm-5v-turbo"),
        "max_context_tokens",
        202752,
        _ZAI + "glm-5v-turbo.md: Context Length 200K",
    ),
    Fact(
        ("glm-5v-turbo", "z-ai/glm-5v-turbo"),
        "max_output_tokens",
        131072,
        _ZAI + "glm-5v-turbo.md: Maximum Output Tokens 128K",
    ),
    Fact(
        ("glm-4.6v", "z-ai/glm-4.6v"),
        "max_context_tokens",
        131072,
        _ZAI + "glm-4.6v.md: Context Length 128K",
    ),
    Fact(
        ("glm-4.6v", "z-ai/glm-4.6v"),
        "max_output_tokens",
        32768,
        _OR + "z-ai/glm-4.6v: max_out=32768",
    ),
    Fact(
        ("glm-4.5v", "z-ai/glm-4.5v"),
        "max_context_tokens",
        65536,
        _OR + "z-ai/glm-4.5v: ctx=65536",
    ),
    Fact(
        ("glm-4.5v", "z-ai/glm-4.5v"),
        "max_output_tokens",
        16384,
        _ZAI + "glm-4.5v.md: Maximum Output Tokens 16K",
    ),
    Fact(
        ("z-ai/glm-5v-turbo", "z-ai/glm-4.6v", "z-ai/glm-4.5v"),
        "supports_structured_output",
        False,
        _OR + "z-ai/glm-4.6v: response_format, no structured_outputs",
    ),
    *(
        Fact(
            ("z-ai/glm-5.3-flash", "z-ai/glm-4.6v", "z-ai/glm-4.5v"),
            field,
            True,
            _OR + "z-ai/glm-4.6v: frequency_penalty, presence_penalty",
        )
        for field in ("supports_frequency_penalty", "supports_presence_penalty")
    ),
    # OpenRouter
    Fact(
        ("deepseek/deepseek-r1",),
        "supports_temperature",
        True,
        _OR + "deepseek/deepseek-r1: temperature, top_p",
    ),
    Fact(
        ("deepseek/deepseek-r1",),
        "supports_top_p",
        True,
        _OR + "deepseek/deepseek-r1: temperature, top_p",
    ),
    Fact(
        ("openai/gpt-5.4",),
        "supports_original_image_detail",
        False,
        _OR + "list: no image detail levels (undocumented: high)",
    ),
    *(
        Fact(
            ("openai/gpt-6-luna",),
            field,
            value,
            _OR + "openai/gpt-6-luna: reasoning, reasoning_effort; no temperature",
        )
        for field, value in (
            ("is_reasoning_model", True),
            ("supports_reasoning_effort", True),
            ("supports_temperature", False),
            ("supports_top_p", False),
        )
    ),
    *(
        Fact(
            ("openai/gpt-4o",),
            field,
            True,
            _OR + "openai/gpt-4o: frequency_penalty, presence_penalty",
        )
        for field in ("supports_frequency_penalty", "supports_presence_penalty")
    ),
    *(
        Fact(
            ("anthropic/claude-opus-5.5",),
            field,
            False,
            _OR + "anthropic/claude-opus-5.5: parameters without temperature, top_p",
        )
        for field in ("supports_temperature", "supports_top_p")
    ),
    *(
        Fact(
            ("qwen/qwen3-vl-235b-a22b-instruct",),
            field,
            value,
            _OR + "qwen/qwen3-vl-235b-a22b-instruct: ctx 262144, max out 32768",
        )
        for field, value in (
            ("is_reasoning_model", False),
            ("supports_reasoning_effort", False),
            ("max_context_tokens", 262144),
            ("max_output_tokens", 32768),
        )
    ),
    *(
        Fact(
            ("qwen/qwen3.5-flash-02-23",),
            field,
            value,
            _OR + "qwen/qwen3.5-flash-02-23 (endpoints): ctx 1000000, max out 65536",
        )
        for field, value in (
            ("max_context_tokens", 1000000),
            ("max_output_tokens", 65536),
        )
    ),
)
"""The settled values, each with its source."""

_GEMINI_NO_SAMPLERS_ROUTED = (
    "google/gemini-3.5-flash",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.6-flash",
    "google/gemini-3.7-flash",
    "google/gemini-3.8-flash",
    "google/gemini-4-argon",
    "google/gemini-4-carbon",
    "google/gemini-4-neon",
    "google/gemini-4-hydrogen",
    "google/gemini-helium",
)
_KIMI_K3 = ("moonshotai/kimi-k3", "moonshotai/kimi-k3.1-pro")

ROUTED_FACTS: tuple[Fact, ...] = (
    *(
        Fact(
            _GEMINI_NO_SAMPLERS_ROUTED,
            field,
            False,
            _GG + "whats-new-gemini-3.6: in-range values are ignored, others fail",
        )
        for field in ("supports_temperature", "supports_top_p")
    ),
    *(
        Fact(
            ("google/gemini-3.1-flash-image", "google/gemini-nano-banana-2.1"),
            field,
            False,
            _GG + "models/gemini-3.1-flash-image: Structured outputs / Not supported",
        )
        for field in ("supports_structured_output", "supports_json_mode")
    ),
    *(
        Fact(
            ("openai/gpt-5.4-pro", "openai/gpt-5.2-pro"),
            field,
            False,
            _OA + "models/gpt-5.4-pro: Structured outputs / Not supported",
        )
        for field in ("supports_structured_output", "supports_json_mode")
    ),
    Fact(
        ("openai/gpt-5.3-codex",),
        "reasoning_efforts",
        _LOW_TO_XHIGH,
        _OA + "models/gpt-5.3-codex: low, medium, high, and xhigh",
    ),
    Fact(
        ("mistralai/mistral-large-4-0",),
        "reasoning_efforts",
        _LOW_TO_HIGH,
        "docs.mistral.ai/capabilities/reasoning: low, medium, high; not none",
    ),
    Fact(
        _KIMI_K3,
        "reasoning_efforts",
        _LOW_HIGH_MAX,
        "platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart: always thinks",
    ),
    *(
        Fact(
            _KIMI_K3,
            field,
            False,
            "platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart: fixed, omit",
        )
        for field in ("supports_temperature", "supports_top_p")
    ),
    *(
        Fact(
            ("minimax/minimax-m3.1-flash",),
            field,
            False,
            "platform.minimax.io/docs/api-reference/text-openai-api: fixed values",
        )
        for field in ("supports_temperature", "supports_top_p")
    ),
)
"""Values of OpenRouter ids that the vendor's documentation states otherwise
than OpenRouter's catalog; they hold for the variants and aliases of an id too."""
