"""
normalizer.py
=============
Funções de normalização de texto para comparação robusta entre
regras do gabarito e texto extraído pela Docling.
"""

import re
import unicodedata


def normalize(text: str) -> str:
    """
    Normalização robusta de texto:
    - Remove hifenização de quebra de linha  (ex: "apre-\\nsentar" → "apresentar")
    - Colapsa quebras de linha em espaço
    - Remove acentos (NFD → filtra marcas diacríticas)
    - Lowercase e strip
    - Remove caracteres de controle / Unicode invisíveis
    - Colapsa múltiplos espaços
    """
    if not isinstance(text, str):
        return ""

    # Remove hifenização de quebra de linha
    text = re.sub(r"-\s*\n\s*", "", text)

    # Colapsa quebras de linha em espaço
    text = re.sub(r"\s+", " ", text)

    # Remove acentos
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    # Lowercase + strip
    text = text.lower().strip()

    # Remove caracteres de controle e invisíveis (mantém espaço ASCII normal)
    text = re.sub(r"[^\x20-\x7e\u00c0-\u024f]", " ", text)

    # Colapsa espaços novamente
    text = re.sub(r"\s+", " ", text).strip()

    return text


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """
    Divide o texto em chunks sobrepostos.
    Evita que regras que cruzam limites de página/seção sejam perdidas.

    Args:
        text:    Texto normalizado completo.
        size:    Tamanho máximo de cada chunk (em caracteres).
        overlap: Sobreposição entre chunks consecutivos.

    Returns:
        Lista de strings (chunks).
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks
