"""data/sources.yaml -> validated Source objects (Pydantic), the single source of document metadata."""

from __future__ import annotations

from datetime import date
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .config import SOURCES

DocType = Literal["law", "regulation", "order", "clarification", "guidance", "internal", "faq"]


class Source(BaseModel):
    id: str
    title: str
    file: str
    doc_type: DocType
    url: str | None = None
    work: str | None = None             # same act in several editions -> same work
    valid_from: date | None = None
    valid_to: date | None = None        # filled automatically from the next edition of the same work
    is_current: bool | None = None
    access: list[str] = Field(default_factory=lambda: ["all"])

    @model_validator(mode="after")
    def _defaults(self) -> "Source":
        if self.work is None:
            self.work = self.id
        return self


def load_sources() -> list[Source]:
    raw = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    sources = [Source(**{**defaults, **d}) for d in raw["documents"]]
    ids = [s.id for s in sources]
    if dupes := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate ids in sources.yaml: {sorted(dupes)}")
    return sources
