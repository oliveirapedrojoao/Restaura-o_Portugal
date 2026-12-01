#!/usr/bin/env bash
# Pipeline completo. Uso: bash scripts/run_all.sh            (reproduz o site publicado: 451 passagens)
#                         bash scripts/run_all.sh --strict   (variante restritiva: regras e revisões adicionais)
set -euo pipefail
cd "$(dirname "$0")/.."
FLAG="${1:-}"
[ "$(ls work/raw 2>/dev/null | wc -l)" -gt 0 ] || bash scripts/unpack_corpus.sh
python scripts/extract.py                       # 1. léxico -> work/meta/candidates.json, docs.json
python scripts/classify.py $FLAG                # 2. regras + embeddings + regressão logística -> work/meta/occ.json
python scripts/build_passages.py $FLAG          # 3. revisões manuais -> work/meta/passages*.json
python scripts/pages_offline.py                 # 4. página impressa de cada passagem -> work/meta/pages.json
[ -f work/w2v/full.model ] || python scripts/w2v.py   # 5. word2vec (≈25 min em 2 CPUs)
python scripts/analyze.py                       # 6. estatísticas, keyness, rede, clusters -> site/data.json, site/passages.json
python scripts/export_tables.py                 # 7. tabelas CSV/JSON -> data/
echo "Concluído. Abra site/index.html através de um servidor local: python -m http.server -d site"
