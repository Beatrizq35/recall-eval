"""
models.py
=========
Dataclasses que representam os resultados da avaliação de revocação.
Separar os modelos facilita serialização, testes e extensão futura.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Resultado por regra individual
# ---------------------------------------------------------------------------

@dataclass
class RuleResult:
    rule_id: str
    rule_text: str

    # Resultados por estratégia
    found_exact: bool
    found_fuzzy: bool
    found_tfidf: bool

    score_fuzzy: float    # 0–100
    score_tfidf: float    # 0.0–1.0

    best_snippet: str     # Trecho do texto onde a regra foi (ou quase) encontrada
    diagnosis: str = field(init=False)

    def __post_init__(self) -> None:
        if self.found_exact:
            self.diagnosis = "✅ Encontrada (exata)"
        elif self.found_fuzzy and self.found_tfidf:
            self.diagnosis = "✅ Encontrada (fuzzy + tfidf)"
        elif self.found_fuzzy:
            self.diagnosis = "⚠️  Encontrada (fuzzy)"
        elif self.found_tfidf:
            self.diagnosis = "⚠️  Encontrada (tfidf)"
        else:
            self.diagnosis = "❌ NÃO encontrada"

    @property
    def found(self) -> bool:
        return self.found_exact or self.found_fuzzy or self.found_tfidf


# ---------------------------------------------------------------------------
# Resultado agregado por documento
# ---------------------------------------------------------------------------

@dataclass
class DocumentResult:
    document_name: str
    total_rules: int
    results: list[RuleResult]

    @property
    def found_count(self) -> int:
        return sum(1 for r in self.results if r.found)

    @property
    def recall(self) -> float:
        if self.total_rules == 0:
            return 0.0
        return self.found_count / self.total_rules

    @property
    def not_found(self) -> list[RuleResult]:
        return [r for r in self.results if not r.found]

    @property
    def warnings(self) -> list[RuleResult]:
        """Regras encontradas apenas por fuzzy ou tfidf (não pela busca exata)."""
        return [
            r for r in self.results
            if r.found and not r.found_exact
        ]
