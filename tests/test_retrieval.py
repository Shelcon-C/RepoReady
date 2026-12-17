import json
from datetime import date
from importlib.resources import files
from urllib.parse import urlsplit

import pytest

from repoready.retrieval import KnowledgeRetriever


def write_corpus(tmp_path, entries):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def entry(identifier, title, content, **overrides):
    return {
        "id": identifier,
        "title": title,
        "applicable_problem": "An extension build failure",
        "content": content,
        "source_url": "https://docs.python.org/3.14/extending/extending.html",
        "versions": "CPython source extension builds",
        "python_versions": "",
        "platforms": ["any"],
        "verified_at": "2026-12-03",
        **overrides,
    }


def test_real_bm25_ranks_matching_notes_and_keeps_citations(tmp_path):
    corpus = [
        entry("cython", "Cython compilation", "Cython translates pyx source before a compiler builds it."),
        entry("headers", "Native headers", "Python.h is the CPython C API header."),
        entry("network", "Container DNS", "Inspect container DNS and name resolution."),
    ]
    retriever = KnowledgeRetriever(write_corpus(tmp_path, corpus))
    hits = retriever.search("CYTHON compilation pyx", top_k=3)
    assert [hit["id"] for hit in hits] == ["cython"]
    assert hits[0]["score"] > 0
    assert hits[0]["source_url"] == "https://docs.python.org/3.14/extending/extending.html"
    assert hits[0]["warnings"] == []
    assert hits[0]["applicable_problem"] == "An extension build failure"


def test_no_keyword_overlap_and_blank_queries_are_recorded(tmp_path):
    retriever = KnowledgeRetriever(write_corpus(tmp_path, [entry("headers", "Headers", "Python.h compiler")]))
    assert retriever.search("unrelatedgalaxy") == []
    assert retriever.search("   ") == []
    assert [(record.query, record.top_k, record.results) for record in retriever.records] == [
        ("unrelatedgalaxy", 3, []),
        ("   ", 3, []),
    ]


def test_common_term_in_tiny_corpus_still_has_positive_score(tmp_path):
    notes = [entry("a", "Compiler", "compiler"), entry("b", "Compiler", "compiler")]
    hits = KnowledgeRetriever(write_corpus(tmp_path, notes)).search("compiler")
    assert [hit["id"] for hit in hits] == ["a", "b"]
    assert all(hit["score"] > 0 for hit in hits)


@pytest.mark.parametrize("top_k", [0, 6, -1, True, 1.5, "3"])
def test_search_rejects_out_of_bounds_result_counts(top_k):
    with pytest.raises(ValueError, match="top_k"):
        KnowledgeRetriever().search("compiler", top_k=top_k)


def test_query_length_and_type_are_bounded():
    retriever = KnowledgeRetriever()
    assert isinstance(retriever.search("x" * 1000), list)
    for query in ["x" * 1001, None, ["compiler"]]:
        with pytest.raises(ValueError, match="query"):
            retriever.search(query)


def test_top_k_and_serialized_context_are_bounded(tmp_path):
    notes = [entry(f"note-{index}", "Compiler", "compiler " + '\\"\u4e2d' * 3000) for index in range(8)]
    retriever = KnowledgeRetriever(write_corpus(tmp_path, notes))
    hits = retriever.search("compiler", top_k=5)
    assert 1 <= len(hits) <= 5
    assert len(json.dumps(hits)) <= 8000
    assert any("truncat" in warning.lower() for hit in hits for warning in hit["warnings"])
    assert all(hit["source_url"] for hit in hits)
    assert retriever.records[0].model_dump(mode="json")["results"] == hits


def test_applicability_mismatches_are_warnings_without_hiding_evidence(tmp_path):
    notes = [
        entry("headers", "Headers", "Python.h compiler", python_versions=">=3.11,<3.13", platforms=["linux"])
    ]
    path = write_corpus(tmp_path, notes)
    hits = KnowledgeRetriever(path, python_version="3.13", platform="windows").search("Python.h")
    assert len(hits) == 1
    assert any("Python 3.13" in warning for warning in hits[0]["warnings"])
    assert any("windows" in warning for warning in hits[0]["warnings"])
    assert (
        KnowledgeRetriever(path, python_version="3.12", platform="Linux").search("Python.h")[0]["warnings"]
        == []
    )


def test_recorded_results_are_not_changed_by_the_caller(tmp_path):
    retriever = KnowledgeRetriever(write_corpus(tmp_path, [entry("headers", "Headers", "Python.h compiler")]))
    hits = retriever.search("Python.h", top_k=1)
    hits[0]["content"] = "changed"
    hits[0]["warnings"].append("changed")
    recorded = retriever.records[0].model_dump(mode="json")
    assert recorded["query"] == "Python.h"
    assert recorded["top_k"] == 1
    assert recorded["results"][0]["content"] == "Python.h compiler"
    assert recorded["results"][0]["warnings"] == []


def test_empty_corpus_allows_investigation_to_continue(tmp_path):
    retriever = KnowledgeRetriever(write_corpus(tmp_path, []))
    assert retriever.search("compiler") == []
    assert retriever.records[0].results == []


def test_invalid_corpus_metadata_fails_before_search(tmp_path):
    for overrides in [{"source_url": "javascript:alert(1)"}, {"python_versions": "banana"}]:
        with pytest.raises(ValueError):
            KnowledgeRetriever(write_corpus(tmp_path, [entry("bad", "Bad", "compiler", **overrides)]))
    with pytest.raises(ValueError, match="duplicate"):
        KnowledgeRetriever(
            write_corpus(tmp_path, [entry("same", "One", "compiler"), entry("same", "Two", "Cython")])
        )


def test_packaged_notes_have_primary_provenance_and_generic_applicability():
    notes = json.loads(files("repoready").joinpath("knowledge.json").read_text(encoding="utf-8"))
    assert 6 <= len(notes) <= 10
    allowed_hosts = {
        "docs.python.org",
        "pip.pypa.io",
        "setuptools.pypa.io",
        "cython.readthedocs.io",
        "setuptools-scm.readthedocs.io",
        "docs.docker.com",
        "peps.python.org",
    }
    for note in notes:
        assert urlsplit(note["source_url"]).hostname in allowed_hosts
        assert date.fromisoformat(note["verified_at"]) <= date.today()
        assert note["versions"] and note["platforms"] and note["applicable_problem"]
        assert len(note["content"]) < 1800
        assert "envbench" not in json.dumps(note).lower()
    hits = KnowledgeRetriever().search("--no-build-isolation", top_k=1)
    assert hits[0]["id"] == "pip-no-build-isolation"
