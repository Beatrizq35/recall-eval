"""
extractor.py
============
Extrai texto de PDFs usando a biblioteca Docling e salva em TXT na pasta output/.

Fase 1 do projeto: converter o documento em formato legível por máquina.

Uso::

    python -m src.extractor datasets/fraud-rules.pdf
    python -m src.extractor datasets/          # extrai todos os PDFs da pasta
"""

from __future__ import annotations

import sys
from pathlib import Path


def extract_pdf(pdf_path: str | Path, output_dir: str | Path = "output") -> Path:
    """
    Extrai o texto de um PDF com Docling e salva como TXT.

    Args:
        pdf_path:   Caminho para o arquivo PDF.
        output_dir: Diretório onde o TXT será salvo.

    Returns:
        Caminho do arquivo TXT gerado.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        raise ImportError(
            "Docling não está instalado. Execute: pip install docling"
        ) from e

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"⚙️  Extraindo: {pdf_path.name}")
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))

    # Docling exporta para Markdown; usamos o texto limpo via export_to_text()
    try:
        text = result.document.export_to_text()
    except AttributeError:
        # Fallback: markdown também funciona bem para busca textual
        text = result.document.export_to_markdown()

    output_path = output_dir / f"{pdf_path.stem}.txt"
    output_path.write_text(text, encoding="utf-8")
    print(f"✅ Salvo em  : {output_path}  ({len(text):,} caracteres)")
    return output_path


def extract_all(input_dir: str | Path = "datasets", output_dir: str | Path = "output") -> list[Path]:
    """
    Extrai todos os PDFs encontrados em input_dir.

    Args:
        input_dir:  Pasta com os PDFs.
        output_dir: Pasta de saída para os TXTs.

    Returns:
        Lista de caminhos dos arquivos TXT gerados.
    """
    input_dir = Path(input_dir)
    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        print(f"⚠️  Nenhum PDF encontrado em {input_dir}")
        return []

    generated: list[Path] = []
    for pdf in pdfs:
        generated.append(extract_pdf(pdf, output_dir=output_dir))
    return generated


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python -m src.extractor <arquivo.pdf | pasta/>")
        sys.exit(1)

    target = Path(sys.argv[1])
    if target.is_dir():
        extract_all(input_dir=target)
    elif target.suffix.lower() == ".pdf":
        extract_pdf(target)
    else:
        print(f"❌ Argumento inválido: {target}")
        sys.exit(1)
