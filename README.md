# A Restauração de 1640 na Assembleia Nacional (1935–1974)

Análise textual computacional de **todos** os Diários das Sessões da Assembleia Nacional do Estado Novo (I a XI Legislaturas), à procura de qualquer referência aos Restauradores e à Restauração da independência de 1640.

**Resultado principal:** em 2 682 diários (55 594 páginas, 41,4 milhões de palavras), só **293** (11%) mencionam a Restauração, em **451 passagens** e 640 menções confirmadas. Há um pico em 1940, no Duplo Centenário (79 menções por milhão de palavras), e depois uma descida quase contínua, até cerca de 7 por milhão nas VIII e X Legislaturas. Das 968 ocorrências da palavra «restauração», só uma em cada sete se refere a 1640: as restantes falam da «restauração» do próprio regime ou de restaurar coisas (igrejas, comarcas, serviços).

O site interativo está em [`site/`](site/). Para o abrir localmente, corra `python -m http.server -d site` e vá a `http://localhost:8000`.

---

## Estrutura do repositório

```
├── data/
│   ├── catalog/        catalog.csv/.json (2 684 números do catálogo) · documents.csv (2 682 lidos, com nº de palavras)
│   ├── corpus/         dan_leg01.zip … dan_leg11.zip — texto OCR integral, um .txt por diário
│   ├── lexicon/        lexicon.csv — 47 expressões regulares, categoria temática, ambiguidade
│   ├── annotations/    overrides.json — decisões da revisão manual · overrides_strict.json · nomes dos clusters
│   ├── interim/        candidates.json — passagens candidatas · occurrences.csv — cada ocorrência e cada decisão
│   └── processed/      tabelas finais (ver dicionário abaixo)
├── scripts/            pipeline em Python (ver METODOLOGIA.md)
├── site/               index.html + data.json + passages.json (gerados por analyze.py)
├── work/               (gerado, não versionado) textos descomprimidos, ficheiros intermédios, modelos
├── METODOLOGIA.md      descrição técnica completa
├── requirements.txt · CITATION.cff · LICENSE
```

## Reproduzir

```bash
git clone https://github.com/<utilizador>/restauracao-assembleia-nacional
cd restauracao-assembleia-nacional
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # opcional: torch só CPU
pip install -r requirements.txt
bash scripts/unpack_corpus.sh     # descomprime o corpus para work/raw/
bash scripts/run_all.sh           # ≈ 45 min em 2 CPUs (25 min são o word2vec)
```

- **Corpus de raiz:** `python scripts/crawl_catalog.py && python scripts/download.py` volta a descarregar tudo de debates.parlamento.pt. Durante a recolha original, o servidor passou a responder HTTP 403 depois de cerca de 5 000 pedidos. Mantenha a concorrência baixa.
- **Variante restritiva:** `bash scripts/run_all.sh --strict` aplica regras mais exigentes e mais quatro revisões manuais. Retira cerca de 38 passagens, na maioria falsos positivos (resultado: 413 passagens). O site publicado usa a versão padrão (451).
- **Determinismo:** as regras, os embeddings, o classificador, o k-means e o UMAP têm sementes fixas e reproduzem exatamente os números publicados. Isto foi verificado executando o pipeline de raiz. O treino word2vec com várias threads não é determinístico, por isso os vizinhos exatos podem variar ligeiramente.
- **Primeira execução:** descarrega o modelo `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (≈1 GB) para `work/models/`.

## Dicionário de dados (`data/processed/`)

| Ficheiro | Linhas | Colunas |
|---|---:|---|
| `passages.csv` / `.json` | 475 | `id, date, legislature, issue, session, class_` (hist = 1640, topo = toponímia «Restauradores»), `speaker, page, url, cluster, terms, proto_sim, text` |
| `series_by_year.csv` | 40 | `y, tokens, docs`; para cada classe (`hist, topo, regime, other`): ocorrências, `_pass` (passagens), `_pm` (por milhão de palavras); `hist_docs` |
| `by_legislature.csv` | 11 | `leg, years, tokens, docs, hist, hist_pass, hist_docs, pm` |
| `by_month.csv` | 12 | `m, hist_pass, docs` |
| `terms.csv` | 47 | `tid, lab, cat, amb, cand` (encontradas), `hist` (confirmadas), `topo`, contagem por período |
| `senses_restauracao.csv` | 3 | ocorrências da palavra «restauração» por sentido e período |
| `categories_by_year.csv` | 164 | `category, year, n` |
| `speakers.csv` | 30 | `name, n, first, last` |
| `keyness_all.csv`, `keyness_by_period.csv` | 80 / 135 | `w` palavra, `k` log-likelihood (G²), `f` frequência |
| `collocates.csv` | 40 | `w, f, ll, pmi` (janela ±8 palavras) |
| `lexical_fields.csv` | 30 | `period, field, per10k, ratio` (sobre-representação face ao corpus) |
| `network_nodes.csv`, `network_edges.csv` | 40 / 140 | rede de coocorrência (posições do layout, comunidade, PMI) |
| `clusters.csv`, `semantic_map_points.csv` | 5 / 451 | agrupamentos semânticos e coordenadas UMAP |
| `w2v_neighbours.csv`, `w2v_drift.csv` | 504 / 13 | vizinhos word2vec (global e por período) e deriva semântica |
| `issues.csv` | 2 682 | cada diário, com o número de passagens sobre 1640 |
| `classifier_cv.json` | — | validação cruzada do classificador |

Em `data/interim/occurrences.csv`, cada uma das 2 226 ocorrências candidatas regista a etiqueta da regra, a previsão e a probabilidade do modelo, a similaridade com frases-protótipo, a etiqueta final e a sua origem (`regra`, `modelo`, `revisão`).

## Cuidados

- O texto vem do OCR do arquivo e tem erros e tabelas omitidas.
- O classificador e a revisão manual não são perfeitos. Uma auditoria aleatória de 40 passagens encontrou cerca de 6 erros, por isso conte com 15–20% de ruído. Confirme cada passagem no original (a coluna `url` aponta para a página do Diário) antes de a citar.
- Dois números do catálogo não foram descarregados (HTTP 403).

## Licenças e direitos

- **Código:** MIT (ver `LICENSE`).
- **Dados derivados:** sugere-se CC BY 4.0. Altere se preferir.
- **Textos parlamentares:** em princípio, estão excluídos da proteção do direito de autor (CDADC, art. 7.º). Confirme as condições de reutilização do portal debates.parlamento.pt, da Assembleia da República, antes de redistribuir o corpus. Isto não é aconselhamento jurídico.

## Citar

Ver `CITATION.cff`.
