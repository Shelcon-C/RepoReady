"""Bounded, source-attributed keyword retrieval for optional build diagnostics."""

from __future__ import annotations

import json
import re
from datetime import date
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import Field, field_validator
from rank_bm25 import BM25Okapi

from .schemas import Record

MAX_CONTEXT_CHARS = 8000
MAX_SNIPPET_CHARS = 1800


class KnowledgeEntry(Record):
    """An original technical note with explicit provenance and applicability."""

    id: str = Field(min_length=1, max_length=96)
    title: str = Field(min_length=1, max_length=160)
    applicable_problem: str = Field(min_length=1, max_length=600)
    content: str = Field(min_length=1, max_length=20000)
    source_url: str = Field(max_length=2048)
    versions: str = Field(min_length=1, max_length=300)
    python_versions: str = Field(default="", max_length=200)
    platforms: list[str] = Field(default_factory=lambda: ["any"], min_length=1, max_length=8)
    verified_at: date

    @field_validator("source_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Knowledge source_url must be an absolute HTTPS URL")
        return value

    @field_validator("python_versions")
    @classmethod
    def validate_versions(cls, value: str) -> str:
        SpecifierSet(value)
        return value

    @field_validator("platforms")
    @classmethod
    def validate_platforms(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or len(item) > 80 for item in value):
            raise ValueError("Knowledge platforms must contain short nonempty names")
        return [item.casefold() for item in value]


class KnowledgeHit(KnowledgeEntry):
    score: float = Field(gt=0, allow_inf_nan=False)
    warnings: list[str] = Field(default_factory=list)


class RetrievalRecord(Record):
    """The actual request and returned context, including unsuccessful searches."""

    query: str = Field(max_length=1000)
    top_k: int = Field(ge=1, le=5)
    python_version: str | None = None
    platform: str | None = None
    results: list[KnowledgeHit] = Field(default_factory=list)


def _tokens(text: str) -> list[str]:
    # Keep package names, Python.h and pip's hyphenated options intact.
    return re.findall(r"\w+(?:[.-]\w+)*", text.casefold())


def _bounded_hit(hit: dict, previous: list[dict]) -> dict | None:
    original = hit["content"]
    hit["content"] = original[:MAX_SNIPPET_CHARS]
    if len(original) > MAX_SNIPPET_CHARS or len(json.dumps([*previous, hit])) > MAX_CONTEXT_CHARS:
        hit["warnings"].append("Content truncated to the retrieval context limit.")
        low, high = 0, len(hit["content"])
        while low < high:
            middle = (low + high + 1) // 2
            hit["content"] = original[:middle]
            if len(json.dumps([*previous, hit])) <= MAX_CONTEXT_CHARS:
                low = middle
            else:
                high = middle - 1
        hit["content"] = original[:low]
    if not hit["content"] or len(json.dumps([*previous, hit])) > MAX_CONTEXT_CHARS:
        return None
    return hit


class KnowledgeRetriever:
    """Use rank-bm25 over a small local corpus; never fetch or execute its content.

    ``knowledge_path=None`` loads the bundled JSON through package resources, so
    retrieval also works from an installed wheel and outside the source tree.
    Python and platform hints describe the target environment, not this process.
    Scores are local ranking signals rather than confidence or factual certainty.
    """

    def __init__(
        self,
        knowledge_path: str | Path | None = None,
        *,
        python_version: str | None = None,
        platform: str | None = None,
    ) -> None:
        source = (
            Path(knowledge_path)
            if knowledge_path is not None
            else files("repoready").joinpath("knowledge.json")
        )
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            raise ValueError("Knowledge corpus must be a JSON list")
        self.entries = [KnowledgeEntry.model_validate(item) for item in payload]
        if len({entry.id for entry in self.entries}) != len(self.entries):
            raise ValueError("Knowledge corpus contains duplicate ids")
        if python_version is not None:
            Version(python_version)
        if platform is not None and (not platform.strip() or len(platform) > 80):
            raise ValueError("platform hint must be a short nonempty name")
        self.python_version = python_version
        self.platform = platform.casefold() if platform is not None else None
        self.records: list[RetrievalRecord] = []
        tokenized = [
            _tokens(f"{entry.title} {entry.applicable_problem} {entry.content}") for entry in self.entries
        ]
        self._document_tokens = [set(tokens) for tokens in tokenized]
        self._index = BM25Okapi(tokenized) if any(tokenized) else None
        if self._index is not None:
            # Okapi IDFs can be nonpositive for common terms in tiny corpora.
            # A positive floor keeps those matches usable; overlap is required below.
            for term, idf in self._index.idf.items():
                self._index.idf[term] = max(idf, 1e-6)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return at most five cited snippets and 8,000 JSON characters of context."""
        if not isinstance(query, str) or len(query) > 1000:
            raise ValueError("query must be a string of at most 1000 characters")
        if type(top_k) is not int or not 1 <= top_k <= 5:
            raise ValueError("top_k must be an integer between 1 and 5")
        tokens = _tokens(query)
        results: list[dict] = []
        if tokens and self._index is not None:
            scores = self._index.get_scores(tokens)
            matched = [
                index for index, terms in enumerate(self._document_tokens) if terms.intersection(tokens)
            ]
            ranked = sorted(matched, key=lambda index: (-scores[index], self.entries[index].id))
            for index in ranked:
                entry = self.entries[index]
                hit = entry.model_dump(mode="json")
                hit.update(score=float(scores[index]), warnings=[])
                if self.python_version and self.python_version not in SpecifierSet(entry.python_versions):
                    hit["warnings"].append(
                        f"Python {self.python_version} is outside this note's applicability "
                        f"({entry.python_versions})."
                    )
                if self.platform and "any" not in entry.platforms and self.platform not in entry.platforms:
                    hit["warnings"].append(
                        f"Platform {self.platform} differs from this note's applicability "
                        f"({', '.join(entry.platforms)})."
                    )
                bounded = _bounded_hit(hit, results)
                if bounded is not None:
                    results.append(bounded)
                if len(results) == top_k:
                    break
        self.records.append(
            RetrievalRecord(
                query=query,
                top_k=top_k,
                python_version=self.python_version,
                platform=self.platform,
                results=[KnowledgeHit.model_validate(hit) for hit in results],
            )
        )
        return results
