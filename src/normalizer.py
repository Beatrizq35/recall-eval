"""
normalizer.py
=============
Funções de normalização de texto para comparação robusta entre
regras do gabarito e texto extraído pela Docling.
"""

import re
import unicodedata
from collections import Counter


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n{2,}", text) if paragraph.strip()]
    return paragraphs


def _remove_repeated_paragraphs(text: str, min_occurrences: int = 2, max_paragraph_chars: int = 250) -> str:
    paragraphs = _split_paragraphs(text)
    normalized_paragraphs = [re.sub(r"\s+", " ", paragraph) for paragraph in paragraphs]
    counts = Counter(normalized_paragraphs)
    repeated = {
        paragraph
        for paragraph, count in counts.items()
        if count >= min_occurrences and len(paragraph) <= max_paragraph_chars
    }
    cleaned = [paragraph for paragraph, normalized in zip(paragraphs, normalized_paragraphs) if normalized not in repeated]
    return "\n\n".join(cleaned)


def _remove_repeated_lines(text: str, min_occurrences: int = 2, max_line_length: int = 200) -> str:
    lines = text.splitlines()
    stripped_lines = [line.strip() for line in lines]
    counts = Counter(line for line in stripped_lines if line)
    repeated = {
        line
        for line, count in counts.items()
        if count >= min_occurrences
        and len(line) <= max_line_length
        and not re.fullmatch(r"\d+|page\s*\d+|^\w{1,3}$", line, flags=re.IGNORECASE)
    }
    cleaned = [line for line, stripped in zip(lines, stripped_lines) if stripped not in repeated]
    return "\n".join(cleaned)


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

    # Trata cabeçalhos e rodapés que se repetem em várias páginas
    text = _remove_repeated_paragraphs(text)
    text = _remove_repeated_lines(text)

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
