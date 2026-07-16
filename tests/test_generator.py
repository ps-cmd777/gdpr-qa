"""Unit tests for citation extraction/validation and golden dataset integrity.

No network calls — everything here runs offline.
"""

import json
from pathlib import Path

from app.generator import extract_citations, validate_citations
from app.retriever import Chunk


def make_chunk(article: str) -> Chunk:
    return Chunk(
        chunk_id="x",
        text="...",
        score=0.9,
        article_number=article,
        page_number=1,
        chunk_index_in_article=0,
        token_count=100,
    )


class TestExtractCitations:
    def test_single_citation(self):
        assert extract_citations(
            "Breaches go to the SA within 72 hours [Article 33]."
        ) == ["33"]

    def test_dedupes_preserving_order(self):
        text = "First [Article 33], then [Article 34], again [Article 33]."
        assert extract_citations(text) == ["33", "34"]

    def test_subparagraph_reference(self):
        assert extract_citations("See [Article 33(1)] for the deadline.") == ["33"]

    def test_no_citations(self):
        assert (
            extract_citations(
                "This question is not addressed in the retrieved GDPR text."
            )
            == []
        )

    def test_ignores_non_citation_brackets(self):
        assert extract_citations("See [Recital 85] and [Section 2].") == []


class TestValidateCitations:
    def test_all_supported(self):
        chunks = [make_chunk("33"), make_chunk("34")]
        assert validate_citations(["33", "34"], chunks) == []

    def test_flags_unretrieved_article(self):
        chunks = [make_chunk("33")]
        assert validate_citations(["33", "99"], chunks) == ["99"]

    def test_empty_citations(self):
        assert validate_citations([], [make_chunk("33")]) == []


class TestGoldenDataset:
    def _cases(self):
        path = Path(__file__).parent.parent / "evals" / "golden.json"
        return json.loads(path.read_text())["cases"]

    def test_ids_unique(self):
        ids = [c["id"] for c in self._cases()]
        assert len(ids) == len(set(ids))

    def test_categories_valid(self):
        assert {c["category"] for c in self._cases()} == {
            "factual",
            "multi_hop",
            "out_of_scope",
        }

    def test_out_of_scope_has_no_expected_articles(self):
        for c in self._cases():
            if c["category"] == "out_of_scope":
                assert c["expected_articles"] == [], c["id"]
            else:
                assert c["expected_articles"], c["id"]

    def test_expected_articles_are_valid_numbers(self):
        for c in self._cases():
            for article in c["expected_articles"]:
                assert article.isdigit() and 1 <= int(article) <= 99, c["id"]
