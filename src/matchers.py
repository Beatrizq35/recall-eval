"""
matchers.py
===========
Estratégias de busca para verificar se uma regra do gabarito
está presente no texto extraído.

Três abordagens complementares:
  1. Busca exata           — rápida, sem tolerância a erros
  2. Busca fuzzy           — tolerante a pequenos ruídos (rapidfuzz)
  3. Busca TF-IDF          — similaridade de vocabulário (scikit-learn)
"""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Resultado individual de cada matcher
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    found: bool
    score: float          # 0–100 para fuzzy; 0.0–1.0 para TF-IDF; 1.0 para exata
    best_chunk: str       # Trecho do texto onde a regra foi (ou quase foi) encontrada


# ---------------------------------------------------------------------------
# Matcher 1 — Busca exata
# ---------------------------------------------------------------------------

def exact_match(rule_norm: str, full_text_norm: str) -> MatchResult:
    """
    Verifica se a regra normalizada está contida no texto normalizado.
    Extrai o contexto ao redor da ocorrência para diagnóstico.
    """
    found = rule_norm in full_text_norm
    if found:
        pos = full_text_norm.find(rule_norm)
        ctx_start = max(0, pos - 60)
        ctx_end = pos + len(rule_norm) + 60
        chunk = full_text_norm[ctx_start:ctx_end]
    else:
        chunk = ""
    return MatchResult(found=found, score=1.0 if found else 0.0, best_chunk=chunk)


# ---------------------------------------------------------------------------
# Matcher 2 — Busca fuzzy (partial_ratio)
# ---------------------------------------------------------------------------

def fuzzy_match(
    rule_norm: str,
    chunks: list[str],
    threshold: int = 80,
) -> MatchResult:
    """
    Compara a regra com cada chunk via rapidfuzz.partial_ratio.
    partial_ratio é ideal para buscar substrings similares dentro de trechos maiores.

    Args:
        rule_norm:  Regra normalizada.
        chunks:     Lista de chunks do texto normalizado.
        threshold:  Pontuação mínima (0–100) para considerar encontrada.

    Returns:
        MatchResult com o melhor score e o chunk correspondente.
    """
    best_score = 0.0
    best_chunk = ""
    for chunk in chunks:
        score = fuzz.partial_ratio(rule_norm, chunk)
        if score > best_score:
            best_score = score
            best_chunk = chunk
    return MatchResult(
        found=best_score >= threshold,
        score=best_score,
        best_chunk=best_chunk,
    )


# ---------------------------------------------------------------------------
# Matcher 3 — Busca TF-IDF (similaridade de cosseno)
# ---------------------------------------------------------------------------

def tfidf_match(
    rule_norm: str,
    chunks: list[str],
    threshold: float = 0.65,
) -> MatchResult:
    """
    Vetoriza a regra e os chunks com TF-IDF (bigramas) e compara via cosseno.
    Captura regras cujas palavras-chave estão presentes mesmo com ordem ligeiramente
    diferente ou pequenas variações de formulação.

    Args:
        rule_norm:  Regra normalizada.
        chunks:     Lista de chunks do texto normalizado.
        threshold:  Similaridade mínima (0.0–1.0) para considerar encontrada.

    Returns:
        MatchResult com o melhor score e o chunk correspondente.
    """
    if not chunks:
        return MatchResult(found=False, score=0.0, best_chunk="")

    corpus = chunks + [rule_norm]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(corpus)
        sims = cosine_similarity(vec[-1], vec[:-1]).flatten()
        idx = int(sims.argmax())
        score = float(sims[idx])
        return MatchResult(
            found=score >= threshold,
            score=round(score, 4),
            best_chunk=chunks[idx],
        )
    except Exception:
        return MatchResult(found=False, score=0.0, best_chunk="")
