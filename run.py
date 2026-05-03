"""
run.py
======
Ponto de entrada principal do projeto recall-eval.

Modos de uso
------------

1. Extrair texto de todos os PDFs (Fase 1):
   python3 run.py extract

2. Avaliar um único documento (Fase 2):
   python3 run.py eval --gt ground-truth/fraud-rules.csv --txt output/fraud-rules.txt
   python3 run.py eval --gt ground-truth/ppbrules-rules.csv --txt output/ppbrules-rules.txt
   python3 run.py eval --gt ground-truth/restaurant-rules.csv --txt output/restaurant-rules.txt
   python3 run.py eval --gt ground-truth/sisu-rules.csv --txt output/sisu-rules.txt
   python3 run.py eval --gt ground-truth/tax-rules.csv --txt output/tax-rules.txt

3. Avaliar todos os documentos em lote:
   python3 run.py batch

4. Pipeline completo (extração + avaliação em lote):
   python3 run.py all
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Pares padrão (gabarito → texto extraído)
# ---------------------------------------------------------------------------
DEFAULT_PAIRS = [
    ("ground-truth/fraud-rules.csv",      "output/fraud-rules.txt"),
    ("ground-truth/ppbrules-rules.csv",   "output/ppbrules-rules.txt"),
    ("ground-truth/restaurant-rules.csv", "output/restaurant-rules.txt"),
    ("ground-truth/sisu-rules.csv",       "output/sisu-rules.txt"),
    ("ground-truth/tax-rules.csv",        "output/tax-rules.txt"),
]


def cmd_extract(args: argparse.Namespace) -> None:
    from src.extractor import extract_all
    extract_all(input_dir=args.datasets, output_dir=args.output)


def cmd_eval(args: argparse.Namespace) -> None:
    from src.evaluator import RecallEvaluator
    evaluator = RecallEvaluator(
        ground_truth_path=args.gt,
        extracted_text_path=args.txt,
        fuzzy_threshold=args.fuzzy,
        tfidf_threshold=args.tfidf,
    )
    result = evaluator.evaluate()
    evaluator.print_report(result)
    if args.csv:
        evaluator.export_csv(result, args.csv)
    if args.json:
        evaluator.export_json(result, args.json)


def cmd_batch(args: argparse.Namespace) -> None:
    from src.batch import run_batch

    # Filtra apenas pares cujos arquivos existem
    valid_pairs = [
        (gt, txt)
        for gt, txt in DEFAULT_PAIRS
        if Path(gt).exists() and Path(txt).exists()
    ]
    missing = len(DEFAULT_PAIRS) - len(valid_pairs)
    if missing:
        print(f"⚠️  {missing} par(es) ignorado(s): arquivo não encontrado.")
    if not valid_pairs:
        print("❌ Nenhum par válido encontrado. Execute 'python run.py extract' primeiro.")
        sys.exit(1)

    run_batch(
        valid_pairs,
        fuzzy_threshold=args.fuzzy,
        tfidf_threshold=args.tfidf,
        export_csv=args.export_csv,
        export_json=args.export_json,
    )


def cmd_all(args: argparse.Namespace) -> None:
    cmd_extract(args)
    cmd_batch(args)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="recall-eval — avaliação de revocação de regras normativas",
    )
    parser.add_argument("--fuzzy", type=int, default=80,
                        help="Limiar de score fuzzy (0–100). Default: 80")
    parser.add_argument("--tfidf", type=float, default=0.65,
                        help="Limiar TF-IDF (0.0–1.0). Default: 0.65")
    parser.add_argument("--datasets", default="datasets",
                        help="Pasta com os PDFs. Default: datasets/")
    parser.add_argument("--output", default="output",
                        help="Pasta de saída para TXTs e relatórios. Default: output/")

    sub = parser.add_subparsers(dest="command", required=True)

    # extract
    sub.add_parser("extract", help="Fase 1: extrai texto dos PDFs com Docling")

    # eval
    p_eval = sub.add_parser("eval", help="Fase 2: avalia um único documento")
    p_eval.add_argument("--gt",  required=True, help="Caminho do CSV gabarito")
    p_eval.add_argument("--txt", required=True, help="Caminho do TXT extraído")
    p_eval.add_argument("--csv", default=None, help="Exportar resultado em CSV")
    p_eval.add_argument("--json", default=None, help="Exportar resultado em JSON")

    # batch
    p_batch = sub.add_parser("batch", help="Fase 2: avalia todos os documentos em lote")
    p_batch.add_argument("--export-csv",  action="store_true", help="Exportar CSVs de resultado")
    p_batch.add_argument("--export-json", action="store_true", help="Exportar JSONs de resultado")

    # all
    p_all = sub.add_parser("all", help="Pipeline completo: extract + batch")
    p_all.add_argument("--export-csv",  action="store_true")
    p_all.add_argument("--export-json", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "extract": cmd_extract,
        "eval":    cmd_eval,
        "batch":   cmd_batch,
        "all":     cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
