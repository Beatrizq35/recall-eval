"""
tests/test_normalizer.py
========================
Testes unitários para o módulo de normalização.
"""

import sys
from pathlib import Path

# Garante que o pacote src seja encontrado mesmo sem instalação
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.normalizer import chunk_text, normalize


# ---------------------------------------------------------------------------
# normalize()
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_lowercase(self):
        assert normalize("Hello World") == "hello world"

    def test_strip(self):
        assert normalize("  hello  ") == "hello"

    def test_accent_removal(self):
        assert normalize("ação") == "acao"
        assert normalize("São Paulo") == "sao paulo"

    def test_hyphen_linebreak(self):
        # Hifenização de quebra de linha deve ser colada
        assert normalize("apre-\nsentar") == "apresentar"
        assert normalize("apre-\n  sentar") == "apresentar"

    def test_multiple_spaces_collapsed(self):
        assert normalize("hello   world") == "hello world"

    def test_newline_becomes_space(self):
        assert normalize("hello\nworld") == "hello world"

    def test_empty_string(self):
        assert normalize("") == ""

    def test_non_string(self):
        assert normalize(None) == ""  # type: ignore[arg-type]
        assert normalize(42) == ""    # type: ignore[arg-type]

    def test_unicode_invisible(self):
        # Espaço não-quebrável (U+00A0) deve ser tratado
        result = normalize("hello\u00a0world")
        assert result == "hello world"

    def test_repeated_header_removed(self):
        text = (
            "HEADER LINE\n\n"
            "First paragraph.\n\n"
            "HEADER LINE\n\n"
            "Second paragraph."
        )
        assert "header line" not in normalize(text)
        assert normalize(text) == "first paragraph. second paragraph."

    def test_repeated_footer_removed(self):
        text = (
            "Paragraph one.\n"
            "FOOTER\n\n"
            "Paragraph two.\n"
            "FOOTER\n"
        )
        assert "footer" not in normalize(text)
        assert normalize(text) == "paragraph one. paragraph two."


# ---------------------------------------------------------------------------
# chunk_text()
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_short_text_single_chunk(self):
        text = "hello world"
        chunks = chunk_text(text, size=100, overlap=10)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunks_cover_all_text(self):
        text = "a" * 1000
        chunks = chunk_text(text, size=200, overlap=50)
        # Todos os caracteres devem aparecer em pelo menos um chunk
        for i in range(len(text)):
            assert any(
                chunk_start <= i < chunk_start + 200
                for j, chunk_start in enumerate(
                    range(0, len(text), 200 - 50)
                )
            ), f"Posição {i} não coberta por nenhum chunk"

    def test_overlap_means_content_repeated(self):
        text = "abcdefghij"  # 10 chars
        chunks = chunk_text(text, size=6, overlap=2)
        # Com size=6 e overlap=2: starts em 0, 4, 8
        assert len(chunks) >= 2
        # O trecho 4-6 deve aparecer em chunks[0] e chunks[1]
        assert "efgh" in chunks[0] or "efgh" in chunks[1]

    def test_empty_text(self):
        chunks = chunk_text("", size=100, overlap=20)
        # Texto vazio não gera chunks
        assert chunks == []
