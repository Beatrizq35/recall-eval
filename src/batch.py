"""
batch.py
========
Avalia múltiplos documentos de uma só vez e imprime um resumo comparativo.

Uso típico::

    from src.batch import run_batch

    pairs = [
        ("ground-truth/fraud-rules.csv",      "output/fraud-rules.txt"),
        ("ground-truth/restaurant-rules.csv",  "output/restaurant-rules.txt"),
        ("ground-truth/sisu-rules.csv",        "output/sisu-rules.txt"),
        ("ground-truth/tax-rules.csv",         "output/tax-rules.txt"),
        ("ground-truth/ppbrules-rules.csv",    "output/ppbrules-rules.txt"),
    ]
    results = run_batch(pairs, export_csv=True, export_json=True)
"""

from __future__ import annotations

from pathlib import Path

from .evaluator import RecallEvaluator
from .models import DocumentResult


def run_batch(
    pairs: list[tuple[str, str]],
    rule_column: str = "rule",
    id_column: str | None = None,
    fuzzy_threshold: int = 80,
    tfidf_threshold: float = 0.65,
    export_csv: bool = False,
    export_json: bool = False,
    output_dir: str = "output",
) -> list[DocumentResult]:
    """
    Avalia uma lista de pares (gabarito, texto_extraido) e exibe resumo final.

    Args:
        pairs:           Lista de tuplas (caminho_csv, caminho_txt).
        rule_column:     Nome da coluna de regras no CSV.
        id_column:       Nome da coluna de ID no CSV (opcional).
        fuzzy_threshold: Limiar para busca fuzzy (0–100).
        tfidf_threshold: Limiar para busca TF-IDF (0.0–1.0).
        export_csv:      Se True, salva resultado de cada doc em CSV.
        export_json:     Se True, salva resultado de cada doc em JSON.
        output_dir:      Diretório para salvar os arquivos exportados.

    Returns:
        Lista de DocumentResult, um por par avaliado.
    """
    results: list[DocumentResult] = []
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for gt_path, txt_path in pairs:
        evaluator = RecallEvaluator(
            ground_truth_path=gt_path,
            extracted_text_path=txt_path,
            rule_column=rule_column,
            id_column=id_column,
            fuzzy_threshold=fuzzy_threshold,
            tfidf_threshold=tfidf_threshold,
        )
        result = evaluator.evaluate()
        evaluator.print_report(result)

        stem = Path(txt_path).stem
        if export_csv:
            evaluator.export_csv(result, out / f"{stem}_eval.csv")
        if export_json:
            evaluator.export_json(result, out / f"{stem}_eval.json")

        results.append(result)

    _print_summary(results)
    return results


def _print_summary(results: list[DocumentResult]) -> None:
    sep = "=" * 65
    print(f"\n{sep}")
    print("  RESUMO GERAL DO LOTE")
    print(sep)
    for r in results:
        bar_filled = int(r.recall * 20)
        bar = "█" * bar_filled + "░" * (20 - bar_filled)
        print(f"  {r.document_name:<35} [{bar}] {r.recall:.1%}")
    avg = sum(r.recall for r in results) / len(results) if results else 0.0
    print(f"\n  Revocação média : {avg:.1%}")
    print(sep)
