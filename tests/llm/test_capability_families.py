"""The capability table reproduces the recorded capability of every model id.

``data/capability_expectations.json`` records the shared table of
``common/capability_table.py`` (regenerated when the tables of the three
tools merged and the vendor facts were settled); this tool adds no audio
flags. Ids are matched after a ``provider:`` or ``models/`` prefix is
removed. The rows hold one id per family, a few dated and dash-spelled
variants, the prefix-override ids, OpenRouter ``vendor/model`` ids and
unknown ids.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chronominer.llm.capabilities import (
    detect_capabilities,
    detect_provider,
)

_DATA = Path(__file__).parent / "data" / "capability_expectations.json"
_ROWS: list[dict[str, Any]] = json.loads(_DATA.read_text(encoding="utf-8"))


def _recorded(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def test_family_table_matches_recorded_capabilities() -> None:
    assert _ROWS
    for row in _ROWS:
        expected = dict(row)
        model = expected.pop("model")
        provider = expected.pop("provider")
        extras = expected.pop("extras")
        caps = detect_capabilities(model)

        assert detect_provider(model) == provider, model
        assert caps.model_name == model
        actual = {name: _recorded(getattr(caps, name)) for name in expected}
        assert actual == expected, model
        assert dict(caps.extras) == extras, model
