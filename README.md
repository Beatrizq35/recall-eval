# recall-eval

Avaliação de **revocação** na extração de regras normativas de documentos textuais com LLM.

Projeto de Iniciação Científica — Fase 2: descobrir se todas as regras presentes no documento original estão sendo capturadas pelo pipeline de extração.

---

## Estrutura do repositório

```
recall-eval/
├── datasets/               # PDFs originais (entrada da Fase 1)
│   ├── fraud-rules.pdf
│   ├── ppbrules-rules.pdf
│   ├── restaurant-rules.pdf
│   ├── sisu-rules.pdf
│   └── tax-rules.pdf
│
├── ground-truth/           # Gabaritos CSV com as regras anotadas manualmente
│   ├── fraud-rules.csv
│   ├── ppbrules-rules.csv
│   ├── restaurant-rules.csv
│   ├── siFsu-rules.csv
│   └── tax-rules.csv
│
├── output/                 # Textos extraídos (TXT) e relatórios gerados
│   └── .gitkeep
│
├── src/                    # Pacote principal
│   ├── __init__.py
│   ├── normalizer.py       # Normalização e chunking de texto
│   ├── matchers.py         # Estratégias de busca (exata, fuzzy, TF-IDF)
│   ├── models.py           # Dataclasses de resultado
│   ├── evaluator.py        # Orquestrador por documento
│   ├── batch.py            # Avaliação em lote
│   └── extractor.py        # Extração de texto via Docling (Fase 1)
│
├── tests/                  # Testes unitários e de integração
│   ├── __init__.py
│   ├── test_normalizer.py
│   ├── test_matchers.py
│   └── test_evaluator.py
│
├── run.py                  # CLI principal
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Estrutura do CSV de gabarito

Cada arquivo CSV deve ter ao menos a coluna `rule` com o texto da regra:

| rule | type | nlc | dc | sql | link |
|------|------|-----|----|-----|------|
| "Countries should identify..." | D | "Verify that..." | [...] | SELECT... | TRUE |

---

## Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/recall-eval.git
cd recall-eval

# 2. Crie e ative um ambiente virtual
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Instale as dependências
pip install -r requirements.txt
```

> **Nota:** A instalação do `docling` pode levar alguns minutos pois inclui modelos de ML para layout de documentos.

---

## Uso

### Fase 1 — Extrair texto dos PDFs

```bash
# Extrai todos os PDFs da pasta datasets/ e salva TXTs em output/
python3 run.py extract

# Extrai um único PDF
python -m src.extractor datasets/fraud-rules.pdf
```

### Fase 2 — Avaliar revocação

```bash
# Avalia um único documento
python run.py eval \
  --gt  ground-truth/fraud-rules.csv \
  --txt output/fraud-rules.txt

# Com exportação de relatórios
python run.py eval \
  --gt  ground-truth/fraud-rules.csv \
  --txt output/fraud-rules.txt \
  --csv output/fraud-rules_eval.csv \
  --json output/fraud-rules_eval.json

# Avalia todos os documentos em lote
python run.py batch

# Avalia em lote e exporta relatórios
python run.py batch --export-csv --export-json
```

### Pipeline completo (Fase 1 + Fase 2)

```bash
python run.py all --export-csv --export-json
```

### Ajuste de limiares

```bash
# Mais tolerante (captura mais regras, mais falsos positivos)
python run.py batch --fuzzy 70 --tfidf 0.50

# Mais restritivo (exige similaridade maior)
python run.py batch --fuzzy 85 --tfidf 0.75
```

---

## Uso como biblioteca Python

```python
from src.evaluator import RecallEvaluator
from src.batch import run_batch

# Documento único
evaluator = RecallEvaluator(
    ground_truth_path="ground-truth/fraud-rules.csv",
    extracted_text_path="output/fraud-rules.txt",
)
result = evaluator.evaluate()
evaluator.print_report(result)
evaluator.export_csv(result, "output/fraud-rules_eval.csv")

# Em lote
pairs = [
    ("ground-truth/fraud-rules.csv",      "output/fraud-rules.txt"),
    ("ground-truth/sisu-rules.csv",       "output/sisu-rules.txt"),
    ("ground-truth/tax-rules.csv",        "output/tax-rules.txt"),
]
results = run_batch(pairs, export_csv=True)
```

---

## Como funciona a avaliação

Para cada regra do gabarito, três estratégias são aplicadas em sequência. A regra é considerada **encontrada** se passar em qualquer uma delas.

| Estratégia | Método | Tolerância |
|---|---|---|
| **Exata** | `substring in text` após normalização | Nenhuma — alta confiança |
| **Fuzzy** | `rapidfuzz.partial_ratio` | Pequenos erros, espaços, hifenização |
| **TF-IDF** | Similaridade de cosseno com bigramas | Variações de vocabulário e ordem |

### Normalização aplicada antes de toda busca

- Remove hifenização de quebra de linha (`"apre-\nsentar"` → `"apresentar"`)
- Remove acentos
- Lowercase
- Colapsa espaços e quebras de linha
- Remove caracteres Unicode invisíveis (ex: espaço não-quebrável `\u00a0`)

O texto é dividido em **chunks sobrepostos** (500 chars, overlap 100) para evitar que regras que cruzam limites de página sejam perdidas.

---

## Testes

```bash
# Executa todos os testes
pytest tests/ -v

# Com cobertura
pip install pytest-cov
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Contexto do projeto

```
Fase 1: Extrair todo o documento em formato legível por máquina  → Docling
Fase 2: Descobrir se estão sendo extraídas TODAS as regras       → este repositório
Fase 3: Extrair a regra estruturada do texto                     → LLM (próxima fase)
```

O LLM entra na **Fase 3**, recebendo como entrada o texto já extraído e estruturado (Fase 1) e produzindo as regras formalizadas. A Fase 2 garante que o insumo para o LLM está completo — sem ela, regras poderiam ser silenciosamente perdidas antes mesmo de chegar ao modelo.
# recall-eval
