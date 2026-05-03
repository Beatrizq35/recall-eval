"""
recall-eval · src
=================
Pacote de avaliação de revocação para extração de regras normativas.

Módulos:
    normalizer  — normalização e chunking de texto
    matchers    — estratégias de busca (exata, fuzzy, TF-IDF)
    models      — dataclasses de resultado (RuleResult, DocumentResult)
    evaluator   — orquestrador por documento (RecallEvaluator)
    batch       — avaliação em lote de múltiplos documentos
    extractor   — extração de texto de PDFs via Docling (Fase 1)
"""

from .batch import run_batch
from .evaluator import RecallEvaluator
from .models import DocumentResult, RuleResult

__all__ = [
    "RecallEvaluator",
    "DocumentResult",
    "RuleResult",
    "run_batch",
]
