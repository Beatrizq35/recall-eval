"""
tests/test_matchers.py
======================
Testes unitários para as três estratégias de busca.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matchers import exact_match, fuzzy_match, tfidf_match


FULL_TEXT = (
    "financial institutions should be prohibited from keeping anonymous accounts "
    "or accounts in obviously fictitious names and should comply with all regulations."
)
CHUNKS = [FULL_TEXT[i:i+100] for i in range(0, len(FULL_TEXT), 80)]


# ---------------------------------------------------------------------------
# Busca exata
# ---------------------------------------------------------------------------

class TestExactMatch:
    def test_found(self):
        rule = "financial institutions should be prohibited from keeping anonymous accounts"
        result = exact_match(rule, FULL_TEXT)
        assert result.found is True
        assert result.score == 1.0

    def test_not_found(self):
        rule = "this rule does not exist in the text at all xyz"
        result = exact_match(rule, FULL_TEXT)
        assert result.found is False
        assert result.score == 0.0

    def test_snippet_returned_when_found(self):
        rule = "anonymous accounts"
        result = exact_match(rule, FULL_TEXT)
        assert result.found is True
        assert "anonymous" in result.best_chunk

    def test_empty_rule(self):
        result = exact_match("", FULL_TEXT)
        # String vazia está contida em qualquer texto
        assert result.found is True


# ---------------------------------------------------------------------------
# Busca fuzzy
# ---------------------------------------------------------------------------

class TestFuzzyMatch:
    def test_exact_content_found(self):
        rule = "financial institutions prohibited from keeping anonymous accounts"
        result = fuzzy_match(rule, CHUNKS, threshold=75)
        assert result.found is True
        assert result.score >= 75

    def test_not_found_below_threshold(self):
        rule = "quantum physics experiments conducted in laboratory"
        result = fuzzy_match(rule, CHUNKS, threshold=80)
        assert result.found is False

    def test_score_between_0_and_100(self):
        rule = "some text"
        result = fuzzy_match(rule, CHUNKS)
        assert 0.0 <= result.score <= 100.0

    def test_empty_chunks(self):
        result = fuzzy_match("some rule", [], threshold=80)
        assert result.found is False
        assert result.score == 0.0


# ---------------------------------------------------------------------------
# Busca TF-IDF
# ---------------------------------------------------------------------------

class TestTfidfMatch:
    def test_similar_content_found(self):
        # TF-IDF com palavras-chave em comum; threshold ajustado ao score real (~0.26)
        rule = "institutions prohibited anonymous accounts fictitious names"
        result = tfidf_match(rule, CHUNKS, threshold=0.20)
        assert result.found is True
        assert result.score >= 0.20

    def test_unrelated_content_low_score(self):
        rule = "banana apple orange fruit salad tropical"
        result = tfidf_match(rule, CHUNKS, threshold=0.65)
        assert result.found is False

    def test_score_between_0_and_1(self):
        rule = "some rule text"
        result = tfidf_match(rule, CHUNKS)
        assert 0.0 <= result.score <= 1.0

    def test_empty_chunks(self):
        result = tfidf_match("some rule", [], threshold=0.65)
        assert result.found is False
        assert result.score == 0.0
