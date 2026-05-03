"""
tests/test_evaluator.py
=======================
Testes de integração para RecallEvaluator usando arquivos temporários.
"""

import sys
import csv
import json
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluator import RecallEvaluator
from src.models import DocumentResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_RULES = [
    "Financial institutions shall maintain records for at least five years.",
    "Countries should identify and assess money laundering risks.",
    "This rule will not be found in the text because it is completely invented.",
]

SAMPLE_TEXT = (
    "Financial institutions shall maintain records for at least five years "
    "to comply with regulatory requirements. Countries should identify and "
    "assess money laundering risks and take appropriate action. "
    "Additional information about compliance procedures follows here."
)


@pytest.fixture
def tmp_files(tmp_path: Path):
    """Cria CSV de gabarito e TXT de texto extraído temporários."""
    # CSV
    csv_path = tmp_path / "test_rules.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rule"])
        writer.writeheader()
        for rule in SAMPLE_RULES:
            writer.writerow({"rule": rule})

    # TXT
    txt_path = tmp_path / "test_text.txt"
    txt_path.write_text(SAMPLE_TEXT, encoding="utf-8")

    return csv_path, txt_path


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------

class TestRecallEvaluator:
    def test_evaluate_returns_document_result(self, tmp_files, tmp_path):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path)
        result = ev.evaluate()
        assert isinstance(result, DocumentResult)

    def test_total_rules_matches_csv(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path)
        result = ev.evaluate()
        assert result.total_rules == len(SAMPLE_RULES)

    def test_at_least_two_rules_found(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path, fuzzy_threshold=70, tfidf_threshold=0.4)
        result = ev.evaluate()
        # As duas primeiras regras estão claramente no texto
        assert result.found_count >= 2

    def test_recall_between_0_and_1(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path)
        result = ev.evaluate()
        assert 0.0 <= result.recall <= 1.0

    def test_not_found_rule_is_flagged(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path, fuzzy_threshold=90, tfidf_threshold=0.9)
        result = ev.evaluate()
        # A terceira regra (inventada) deve estar entre as não encontradas
        not_found_texts = [r.rule_text for r in result.not_found]
        assert SAMPLE_RULES[2] in not_found_texts

    def test_invalid_column_raises_value_error(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path, rule_column="nonexistent_column")
        with pytest.raises(ValueError, match="nonexistent_column"):
            ev.evaluate()

    def test_export_csv(self, tmp_files, tmp_path):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path)
        result = ev.evaluate()
        out_csv = tmp_path / "result.csv"
        ev.export_csv(result, out_csv)
        assert out_csv.exists()
        # Verifica que tem o número certo de linhas (header + N regras)
        lines = out_csv.read_text().splitlines()
        assert len(lines) == len(SAMPLE_RULES) + 1

    def test_export_json(self, tmp_files, tmp_path):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path)
        result = ev.evaluate()
        out_json = tmp_path / "result.json"
        ev.export_json(result, out_json)
        assert out_json.exists()
        data = json.loads(out_json.read_text())
        assert "recall" in data
        assert "rules" in data
        assert len(data["rules"]) == len(SAMPLE_RULES)


class TestDocumentResult:
    def test_properties(self, tmp_files):
        csv_path, txt_path = tmp_files
        ev = RecallEvaluator(csv_path, txt_path, fuzzy_threshold=70, tfidf_threshold=0.4)
        result = ev.evaluate()
        assert result.found_count == len([r for r in result.results if r.found])
        assert len(result.not_found) == result.total_rules - result.found_count
