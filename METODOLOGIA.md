# Metodologia técnica

Este documento descreve, passo a passo, como os 2 682 Diários das Sessões da Assembleia Nacional (1935–1974) foram recolhidos, processados e analisados. Cada secção corresponde a um script em `scripts/`.

```mermaid
flowchart LR
  A[crawl_catalog.py<br/>catálogo] --> B[download.py<br/>texto integral]
  B --> C[common.py<br/>normalização]
  C --> D[extract.py<br/>léxico]
  D --> E[classify.py<br/>regras + embeddings + LR]
  E --> F[build_passages.py<br/>revisão manual]
  F --> G[pages_offline.py<br/>página impressa]
  B --> H[w2v.py<br/>word2vec]
  G --> I[analyze.py<br/>estatística, keyness, rede, clusters]
  H --> I
  I --> J[site/ + export_tables.py → data/processed]
```

## 1. Catálogo (`crawl_catalog.py`)

- **Fonte:** `https://debates.parlamento.pt/catalogo/r2/dan`, a série «Assembleia Nacional» do Estado Novo.
- **Percurso:** três níveis, legislatura (`/01/01` … `/01/11`) → sessão legislativa → tabela de números.
- **Extração:** de cada linha tira-se o número (incluindo suplementos, p. ex. `008S1`), a data e o número de páginas.
- **Resultado:** 2 684 entradas (`data/catalog/catalog.json`), de 10/01/1935 a 26/04/1974. As listagens não têm paginação, o que foi verificado.

## 2. Exportação do texto integral (`download.py`)

- **Pedido:** cada número é obtido com `POST /pagina/export` e os parâmetros `exportType=txt`, `exportControl=documentoCompleto`, `paginaInicial=1`, `paginaFinal=<n.º de páginas>`, além de `periodo, publicacao, serie, legis, sessao, numero, data`. A resposta (`text/plain; charset=UTF-8`) contém o OCR de todas as páginas.
- **Recolha:** três pedidos simultâneos com pausa de 0,3 s, até 8 tentativas com recuo progressivo. Respostas que não sejam `text/plain`, ou a página de verificação do navegador, são rejeitadas.
- **Resultado:** 2 682 números (55 594 páginas, 41 389 328 palavras). Dois foram recusados pelo servidor (HTTP 403). O ponto de acesso `?sft=true` («Texto Completo») exige JavaScript e cookies e não foi usado.

## 3. Normalização (`common.py`)

- **`clean_text`:** junta hifenizações de fim de linha (`restau-\nração` → `restauração`, e `restau- ração` quando a segunda parte começa por minúscula), comprime espaços e normaliza parágrafos.
- **`norm`:** produz um texto paralelo **com o mesmo comprimento**: decomposição Unicode NFD com remoção das marcas combinantes, minúsculas, `º/°→o`, `ª→a`. A correspondência é de 1:1, por isso um *offset* encontrado no texto normalizado é válido no original. Isto permite realçar o termo exato no site.
- **Ortografia:** a remoção de acentos funde as grafias anteriores e posteriores ao Acordo Ortográfico de 1945 (*sôbre/sobre, êste/este*) e variantes do próprio Diário (*Assemblea/Assembleia*).

## 4. Léxico e extração (`extract.py`, `data/lexicon/lexicon.csv`)

**47 expressões regulares**, aplicadas ao texto normalizado, em 7 categorias:

| Categoria | Exemplos |
|---|---|
| O acontecimento | Restauração, 1640, 1.º de Dezembro (com variantes de OCR `l.º`, `1.o`), revolução/movimento de 1640, aclamação de D. João IV, restaurar/recuperar a independência |
| Os Restauradores | `restauradore?s?` |
| Personagens | D. João IV (`iv`, `lv`, `1v`, `4.º`), Duque/Casa de Bragança, conjurados, os Quarenta, Miguel de Vasconcelos, João Pinto Ribeiro, D. Antão de Almada, D. Luísa de Gusmão, Duquesa de Mântua |
| Guerra da Restauração | guerra(s)/campanhas da Restauração, Montes Claros, Ameixial, Linhas de Elvas, Castelo Rodrigo, Montijo (1644), 1668, Schomberg |
| Antecedentes (1580–1640) | domínio/dominação/jugo filipino, castelhano ou espanhol, os Filipes, sessenta anos de cativeiro, União Ibérica, perda da independência, 1580, Alcácer Quibir |
| Império na Restauração | Restauração de Angola, Salvador Correia de Sá, 1648, Pernambuco/Guararapes |
| Memória e comemoração | Duplo Centenário, Comemorações Centenárias, tricentenário, Monumento e Praça dos Restauradores, Sociedade Histórica da Independência, Dia da Restauração, Vila Viçosa |

- **Termos ambíguos:** cada termo é marcado como ambíguo ou não. Os ambíguos (21) passam obrigatoriamente pela desambiguação.
- **Passagens:** ocorrências a menos de 450 caracteres umas das outras são fundidas numa passagem. A janela é alargada 450 caracteres para cada lado e ajustada à fronteira de frase mais próxima.
- **Orador:** é o último padrão `O Sr. <nome>: —` (ou `A Sr.ª D. <nome>:`) anterior à passagem.
- **Resultado:** 2 226 ocorrências candidatas em 1 828 passagens (`data/interim/candidates.json`).

## 5. Desambiguação (`classify.py`)

Cada ocorrência recebe uma janela de ±230 caracteres e é classificada em quatro classes: **hist** (Restauração de 1640 e tudo o que lhe pertence), **topo** (Restauradores como topónimo: praça, estação, túneis), **regime** (a «restauração» do próprio Estado Novo, ou Salazar como «restaurador») e **other** (restaurar igrejas, comarcas, postos; datas de decretos; números).

### 5.1 Regras (etiquetas fracas)

- **Âncoras fortes:** procuradas no contexto, depois de apagar o próprio termo (`1640`, `D. João IV`, `Castela/castelhano`, `Filipe/filipino`, `conjurado`, `aclamação`, `Miguel de Vasconcelos`, `Montes Claros`, `Ameixial`, `1668`, `guerra da Restauração`, `sessenta anos`, `restauração da independência`, `Portugal Restaurado`, `o Restaurador` …). Uma âncora forte implica a classe hist.
- **Frases que incluem o termo** (`HISTP`): *centenários da Fundação e Restauração*, *lutas/época/espírito da Restauração*, *restauração de Portugal / da independência / de 1640*.
- **Sentido do regime** (`REG`): *restauração financeira/económica/nacional/moral*, *restaurador das finanças/da Nação*.
- **Sentido material** (`MAT`): *obras/trabalhos de restauração*, *restauração da igreja/castelo/comarca/serviço…*
- **Regras por termo:**
  - **Datas:** `1 de Dezembro de 19xx`, `de cada ano` → other.
  - **Números:** `1 640 contos`, `1640 t`, número de página `1640 DIÁRIO DAS SESSÕES`, `artigo 1648.º` → other.
  - **Vestefália / Ternate** (1648/1580 fora do contexto português) → other.
  - **Revolução de 5 de Dezembro (1917):** Sidónio Pais, «jornada diplomática de Dezembro último» → other.
  - **Duque de Bragança contemporâneo:** Paço dos Duques em Guimarães, queda de água em Angola, D. Duarte Nuno → other.
  - **Conjura contemporânea** (internacional, comunista) → other.
  - **Comemorações Centenárias:** hist apenas entre 1937 e 1943 ou com âncoras (fundação, restauração, 1940).
  - **Dia da Independência:** com Brasil, Índia ou EUA no contexto → other.
  - **Restauradores:** topo quando há Rossio, Rotunda, metropolitano, túnel ou escalão no contexto.

### 5.2 Embeddings e classificador

- **Embeddings:** as janelas são codificadas com `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768 dimensões, `max_seq_length=160`, vetores normalizados).
- **Variáveis:** embedding, mais o termo em codificação one-hot (peso 0,5), mais um indicador de maiúscula inicial fora de início de frase, mais a densidade de dígitos ×5.
- **Modelo:** `LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000)`, treinada nas ocorrências com etiqueta de regra. Decide as restantes.
- **Sinal auxiliar:** similaridade máxima de cosseno com cinco frases-protótipo sobre 1640 (coluna `proto_sim`).

**Validação cruzada** (5 partições estratificadas, sobre as etiquetas das regras; ver `data/processed/classifier_cv.json`):

| Classe | Precisão | Recall | F1 | n |
|---|---:|---:|---:|---:|
| hist | 0,84 | 0,81 | 0,82 | 590 |
| topo | 0,93 | 0,93 | 0,93 | 27 |
| regime | 0,66 | 0,94 | 0,77 | 187 |
| other | 0,88 | 0,83 | 0,86 | 844 |

## 6. Revisão manual (`build_passages.py`, `data/annotations/overrides.json`)

- **O que foi lido:** todas as decisões positivas tomadas só pelo modelo, todas as negativas duvidosas (`p_hist > 0,15` ou `proto_sim > 0,5`) e amostras aleatórias das decisões das regras.
- **Erros sistemáticos:** foram convertidos em regras novas (secção 5.1).
- **Casos isolados:** 43 foram corrigidos em `overrides.json`, com chave `<diário>|<offset absoluto>|<termo>` e valor = classe.
- **Classe da passagem:** é hist se pelo menos uma ocorrência for hist; caso contrário topo, regime ou other.
- **Auditoria final:** uma amostra aleatória de 40 passagens hist teve cerca de 6 erros, ou seja, cerca de 85% de precisão.
- **Variante `--strict`:** inclui as regras e revisões descobertas nessa auditoria (`overrides_strict.json`) e resulta em 413 passagens.
- **Para continuar a revisão:** `python scripts/review.py hist` ou `python scripts/review.py neg`.

## 7. Página impressa (`pages_offline.py`)

O OCR exportado não tem marcas de página, mas conserva os cabeçalhos impressos: páginas pares `448 DIÁRIO DAS SESSÕES — N.º 154`, ímpares `16 DE MAIO DE 1945 449`.

- **Método:** os cabeçalhos são lidos por expressão regular, filtrados para formar uma sequência crescente, e cada passagem recebe o número do último cabeçalho anterior.
- **Ligações:** o número coincide com a paginação usada nos URLs do portal (`…/<data>/<página>`). Isto foi verificado contra páginas descarregadas: 417 ∈ [407, 422], 241 ∈ [227, 256].
- **Cobertura:** 381 das 475 passagens têm página. As restantes ligam ao início do número.

## 8. Análises (`analyze.py`)

- **Frequências:** ocorrências confirmadas por milhão de palavras. O denominador é o total de palavras (`[a-z]+` no texto normalizado) de todos os diários do ano, legislatura ou período.
- **Períodos:** 1935–1945 (I–III Legislaturas), 1945–1961 (IV–VII) e 1961–1974 (VIII–XI).
- **Janela de foco:** nas análises de vocabulário usam-se só ±300 caracteres em torno de cada menção hist, para evitar contaminação por tabelas e texto vizinho.
- **Keyness:** log-likelihood de Dunning, G² = 2 Σ O·ln(O/E), comparando as janelas de foco com o corpus do mesmo período. Mínimo 3–4 ocorrências e só palavras sobre-representadas.
- **Colocações:** janela de ±8 palavras em torno de `restauração|restauradores|1640|dezembro|independência`, PMI = log₂(O/E) e G².
- **Campos lexicais:** 10 léxicos (providência e fé, pátria, independência, Espanha e Castela, guerra, monarquia, império, regime, comemoração, juventude). A medida é a razão entre a frequência nas janelas de foco e no corpus do período.
- **Rede de coocorrência:** as 40 palavras-chave mais fortes, ligadas por coocorrência na mesma passagem (≥4 vezes, PMI > 0,35). As 140 arestas mais fortes; layout `spring_layout(k=0.55, seed=4)`; comunidades por `greedy_modularity_communities`.
- **Mapa semântico:**
  - Embeddings das janelas de foco (`max_seq_length=256`).
  - `KMeans`, com k entre 5 e 10 escolhido por silhueta de cosseno (k = 5, silhueta = 0,12, o que indica fronteiras difusas).
  - Projeção `UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=42)`.
  - Rótulos por c-TF-IDF e pela leitura das 4 passagens mais próximas do centróide (`data/annotations/cluster_names.json`).
- **Oradores:** os nomes são fundidos ignorando acentos (*Aguedo/Águedo de Oliveira*).

## 9. Word2vec diacrónico (`w2v.py`)

- **Treino:** `gensim.models.Word2Vec`, skip-gram, `vector_size=150`, `window=5`, `negative=5`, `sample=1e-4`. Um modelo global (`min_count=8`, 5 épocas) e três por período (`min_count=5`, 6 épocas).
- **Pré-processamento:** frases separadas por pontuação forte. Expressões fixas são unidas antes do treino: `djoao_iv`, `primeiro_dezembro`, `vila_vicosa`, `montes_claros`, `alcacer_quibir`.
- **Alinhamento:** os modelos de período são alinhados ao último por Procrustes ortogonal (SVD de AᵀB) sobre as palavras comuns entre as 30 000 mais frequentes. A deriva é 1 − cos(v₁, v₃).
- **Limite:** palavras com poucas dezenas de ocorrências por período (1640, D. João IV) têm vizinhanças instáveis.

## 10. Site

- **Construção:** HTML, CSS e JavaScript sem bibliotecas. Os gráficos são SVG desenhados à medida do contentor (`ResizeObserver`), com versões próprias para ecrãs estreitos.
- **Dados:** `fetch()` de `data.json` e `passages.json`.
- **Paleta:** validada para daltonismo (protanopia, deuteranopia e tritanopia; ΔE ≥ 8).
- **Ambiente da análise publicada:** Python 3.13, numpy 2.5.3, scikit-learn 1.9.1, sentence-transformers 6.3.0, torch 2.15 (CPU), gensim 4.4.0, umap-learn 0.6.0, networkx 3.7, pandas 3.0.5.

## Limitações

1. **OCR:** há erros de reconhecimento («tia» por «da», «1O» por «10»), tabelas substituídas por «[Ver Tabela na Imagem]» e cabeçalhos de página colados ao texto.
2. **Orador:** o atribuído é o último indicado antes da passagem. Em pareceres, propostas de lei e expediente pode não ser o autor.
3. **Recall:** o léxico, embora amplo, só encontra o que nomeia. Referências alusivas sem nenhum dos termos («os heróis de Dezembro») podem escapar.
4. **Precisão:** cerca de 85% nas passagens hist, segundo a auditoria. A unidade de contagem (ocorrência, passagem ou diário) está indicada em cada gráfico e tabela.
