"""
evaluator.py
============
Orquestra o pipeline de avaliação de revocação para um documento:

  1. Carrega o gabarito (CSV) e o texto extraído (TXT)
  2. Normaliza ambos
  3. Aplica as três estratégias de busca para cada regra
  4. Retorna um DocumentResult com todos os detalhes
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .matchers import exact_match, fuzzy_match, tfidf_match
from .models import DocumentResult, RuleResult
from .normalizer import chunk_text, normalize


class RecallEvaluator:
    """
    Avalia se as regras de um gabarito CSV estão presentes em um texto TXT extraído.

    Args:
        ground_truth_path: Caminho para o arquivo CSV com as regras (gabarito).
        extracted_text_path: Caminho para o arquivo TXT com o texto extraído.
        rule_column: Nome da coluna no CSV que contém o texto da regra.
        id_column: Nome da coluna de ID (opcional; usa índice se None).
        chunk_size: Tamanho dos chunks para busca fuzzy/TF-IDF.
        chunk_overlap: Sobreposição entre chunks.
        fuzzy_threshold: Limiar de score fuzzy (0–100).
        tfidf_threshold: Limiar de similaridade TF-IDF (0.0–1.0).

    Example::

        evaluator = RecallEvaluator(
            ground_truth_path="ground-truth/fraud-rules.csv",
            extracted_text_path="output/fraud-rules.txt",
        )
        result = evaluator.evaluate()
        evaluator.print_report(result)
        evaluator.export_csv(result, "output/fraud-rules_eval.csv")
    """

    def __init__(
        self,
        ground_truth_path: str | Path,
        extracted_text_path: str | Path,
        rule_column: str = "rule",
        id_column: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        fuzzy_threshold: int = 80,
        tfidf_threshold: float = 0.65,
    ) -> None:
        self.ground_truth_path = Path(ground_truth_path)
        self.extracted_text_path = Path(extracted_text_path)
        self.rule_column = rule_column
        self.id_column = id_column
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.fuzzy_threshold = fuzzy_threshold
        self.tfidf_threshold = tfidf_threshold

    # ------------------------------------------------------------------
    # Carregamento
    # ------------------------------------------------------------------

    def _load_ground_truth(self) -> pd.DataFrame:
        df = pd.read_csv(self.ground_truth_path)
        if self.rule_column not in df.columns:
            available = list(df.columns)
            raise ValueError(
                f"Coluna '{self.rule_column}' não encontrada no CSV.\n"
                f"Colunas disponíveis: {available}"
            )
        return df

    def _load_extracted_text(self) -> str:
        return self.extracted_text_path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Pipeline principal
    # ------------------------------------------------------------------

    def evaluate(self) -> DocumentResult:
        print(f"\nGabarito  : {self.ground_truth_path.name}")
        print(f"Texto     : {self.extracted_text_path.name}")

        df = self._load_ground_truth()
        raw_text = self._load_extracted_text()

        text_norm = normalize(raw_text)
        chunks = chunk_text(text_norm, size=self.chunk_size, overlap=self.chunk_overlap)

        print(f"   → {len(df)} regras no gabarito")
        print(f"   → {len(chunks)} chunks gerados (size={self.chunk_size}, overlap={self.chunk_overlap})")

        rule_results: list[RuleResult] = []

        for idx, row in df.iterrows():
            rule_text = str(row[self.rule_column])
            rule_id = str(row[self.id_column]) if self.id_column else str(int(idx) + 1)  # type: ignore[arg-type]
            rule_norm = normalize(rule_text)

            # Estratégia 1: exata
            em = exact_match(rule_norm, text_norm)

            # Estratégia 2: fuzzy
            fm = fuzzy_match(rule_norm, chunks, threshold=self.fuzzy_threshold)

            # Estratégia 3: TF-IDF
            tm = tfidf_match(rule_norm, chunks, threshold=self.tfidf_threshold)

            # Melhor trecho para diagnóstico
            if em.found:
                best_snippet = em.best_chunk
            elif fm.score >= tm.score * 100:
                best_snippet = fm.best_chunk
            else:
                best_snippet = tm.best_chunk

            rule_results.append(
                RuleResult(
                    rule_id=rule_id,
                    rule_text=rule_text,
                    found_exact=em.found,
                    found_fuzzy=fm.found,
                    found_tfidf=tm.found,
                    score_fuzzy=fm.score,
                    score_tfidf=tm.score,
                    best_snippet=best_snippet[:300],
                )
            )

        return DocumentResult(
            document_name=self.extracted_text_path.name,
            total_rules=len(df),
            results=rule_results,
        )

    # ------------------------------------------------------------------
    # Relatório no terminal
    # ------------------------------------------------------------------

    def print_report(self, result: DocumentResult) -> None:
        sep = "=" * 65
        print(f"\n{sep}")
        print(f"  RELATÓRIO DE REVOCAÇÃO — {result.document_name}")
        print(sep)
        print(f"  Total de regras no gabarito : {result.total_rules}")
        print(f"  Regras encontradas          : {result.found_count}")
        print(f"  Revocação                   : {result.recall:.1%}")
        if result.warnings:
            print(f"  Avisos (não exatas)         : {len(result.warnings)}")
        print(sep)

        print("\n📋 DETALHE POR REGRA:\n")
        for r in result.results:
            short_text = r.rule_text[:90] + ("…" if len(r.rule_text) > 90 else "")
            print(f"  [{r.rule_id:>3}] {r.diagnosis}")
            print(f"         {short_text}")
            if not r.found_exact:
                print(f"         scores → fuzzy={r.score_fuzzy:.1f}/100  tfidf={r.score_tfidf:.4f}")
            print()

        if result.not_found:
            print(sep)
            print(f"  ❌ {len(result.not_found)} REGRA(S) NÃO ENCONTRADA(S):")
            print(sep)
            for r in result.not_found:
                print(f"\n  [{r.rule_id}] {r.rule_text}")
                print(f"  Melhor trecho encontrado no texto:")
                print(f"    \"{r.best_snippet[:200]}\"")
        else:
            print("\n  ✅ Todas as regras foram encontradas!")

        print(f"\n{sep}\n")

    # ------------------------------------------------------------------
    # Exportação
    # ------------------------------------------------------------------

    def export_csv(self, result: DocumentResult, output_path: str | Path) -> None:
        """Exporta resultado detalhado para CSV."""
        rows = [
            {
                "rule_id": r.rule_id,
                "rule_text": r.rule_text,
                "found": r.found,
                "found_exact": r.found_exact,
                "found_fuzzy": r.found_fuzzy,
                "found_tfidf": r.found_tfidf,
                "score_fuzzy": r.score_fuzzy,
                "score_tfidf": r.score_tfidf,
                "diagnosis": r.diagnosis,
                "best_snippet": r.best_snippet,
            }
            for r in result.results
        ]
        pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")
        print(f"📊 CSV exportado → {output_path}")

    def export_json(self, result: DocumentResult, output_path: str | Path) -> None:
        """Exporta resultado em JSON."""
        import json

        data = {
            "document": result.document_name,
            "total_rules": result.total_rules,
            "found": result.found_count,
            "recall": round(result.recall, 4),
            "rules": [
                {
                    "id": r.rule_id,
                    "text": r.rule_text,
                    "found": r.found,
                    "diagnosis": r.diagnosis,
                    "score_fuzzy": r.score_fuzzy,
                    "score_tfidf": r.score_tfidf,
                }
                for r in result.results
            ],
        }
        Path(output_path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"📦 JSON exportado → {output_path}")
