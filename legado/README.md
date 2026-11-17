# Legado

Arquivos que não fazem parte do pipeline atual. Foram mantidos aqui, e não
apagados, para preservar o histórico do projeto.

| Pasta | Conteúdo | Por que saiu do pipeline |
|---|---|---|
| `codigo/src/` | Carga em PostgreSQL (`database.py`, `load_to_database.py`), orquestração Prefect (`workflows/`) e cliente do PNCP (`pncp.py`) | O pipeline roda sobre arquivos; banco e Prefect nunca foram usados, e o cliente do PNCP ficou incompleto |
| `codigo/scripts/` | `init_database.py`, `generate_executive_report.py` | Dependiam do banco ou de saídas antigas |
| `documentacao/` | Resumos, guias e checklists da primeira versão | Descreviam scripts e etapas que não existem mais |
| `notebooks/` | Notebooks de demonstração | Nunca foram executados; os scripts substituem |
| `relatorios_intermediarios/` | Relatórios e fontes LaTeX de etapas anteriores | Substituídos por `relatorio/` |
