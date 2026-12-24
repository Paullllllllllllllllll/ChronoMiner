"""Page images built by the shared render helpers."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from chronominer.extract.images import resolve_image_settings
from chronominer.extract.pdf import PdfPages
from chronominer.spec import ImageSpec
from tests.common.test_render_workers import helpers

__all__ = ["helpers"]


@pytest.mark.usefixtures("helpers")
def test_helpers_keep_the_whole_dpi_of_numeric_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "wide.pdf"
    document = pymupdf.open()
    document.new_page(width=595, height=842).insert_text((40, 80), "Weizen 3 fl")
    document.save(pdf)
    document.close()
    settings, model_type, section = resolve_image_settings(
        "google", "gemini-3.8-flash", ImageSpec(dpi=300, detail="high"), None
    )
    with PdfPages(pdf, settings, model_type, section=section) as pages:
        here = pages._build(0)
        dpi = pages._render_dpi.pop(0)

        def refuse(*_: object) -> None:
            raise AssertionError("built in this process")

        monkeypatch.setattr(PdfPages, "_build", refuse)
        payload = pages.build_payload(0)

    assert payload.base64 == here.base64
    assert payload.provenance["render_dpi"] == dpi
    assert isinstance(payload.provenance["render_dpi"], int)
