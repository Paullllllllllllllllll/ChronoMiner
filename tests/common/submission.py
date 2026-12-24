"""The two steps in which the tools submit a batch part."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from chronominer.common.batch import (
    BatchBackend,
    BatchHandle,
    BatchPart,
    BatchRequest,
    BodyBuilder,
    PartUpload,
)

SID = "6f1c2a9e-4b7d-4c1e-9a55-0d3e8f2b7c10"


def submit_part(
    backend: BatchBackend,
    part: BatchPart,
    *,
    label: str = "batch",
    on_uploaded: Callable[[PartUpload], None] | None = None,
) -> BatchHandle:
    """Upload *part*, then create its batch."""
    upload = backend.upload_part(
        part, submission_id=SID, label=label, on_uploaded=on_uploaded
    )
    return backend.create_part(part, upload, submission_id=SID, label=label)


def submit(
    backend: BatchBackend,
    requests: Sequence[BatchRequest],
    build_body: BodyBuilder,
    *,
    label: str = "batch",
) -> list[BatchHandle]:
    """Submit every part of *requests* in order."""
    parts = backend.plan_parts(requests, build_body)
    return [submit_part(backend, part, label=label) for part in parts]
