"""Corpus statistics, keyness, collocations, lexical fields, co-occurrence network,
semantic clustering of passages and diachronic word2vec -> site/data.json"""
import json, re, sys, os, math, random
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *

OUT = SITE; os.makedirs(OUT, exist_ok=True)
docs = json.load(open(f"{ROOT}/meta/docs.json"))
PA = json.load(open(f"{ROOT}/meta/passages_all.json"))
PR = json.load(open(f"{ROOT}/meta/passages.json"))
pages = json.load(open(f"{ROOT}/meta/pages.json")) if os.path.exists(f"{ROOT}/meta/pages.json") else {}
occinfo = json.load(open(f"{ROOT}/meta/occ.json"))
LAB = {i: (lab, cat) for i, lab, cat, rx, amb in LEX}
PERIODS = [("1935–1945", 1, 3), ("1945–1961", 4, 7), ("1961–1974", 8, 11)]
def period(leg): return next(p for p, a, b in PERIODS if a <= leg <= b)

STOP = set("""a o e é de da do das dos em no na nos nas um uma uns umas que se por para com como mais mas não nao ao aos à às ou
sua seu suas seus ele ela eles elas isto isso aquilo este esta estes estas esse essa esses essas aquele aquela aqueles aquelas
lhe lhes me te nos vos já ja também tambem só so muito muita muitos muitas pelo pela pelos pelas foi ser são sao era eram
há ha tem têm tinha tinham ter sido seja sejam está esta estão estao estava fazer feito fez quando onde quem qual quais
mesmo mesma porque pois assim então entao ainda depois antes sobre entre até ate sem sob desde contra cada todo toda todos
todas outro outra outros outras tal tão tao tanto tanta quanto nosso nossa nossos nossas meu minha vosso vossa sr srs exa
exas ex mo mos presidente deputado deputados orador vozes bem apoiados disse dizer diz sr. v. s. n. d. art artigo lei
decreto quase sempre nunca aqui ali lá la hoje agora vez vezes dia dias ano anos sim nem pode podem poder deve devem
dever será sera seria seriam fosse fossem houve haver havia hão hao vai vão vao ir apenas só qualquer quaisquer alguns
algumas algum alguma nenhum nenhuma bem mal maior menor grande grandes pouco pouca tudo nada coisa coisas modo forma
faz fazem fizeram feitos feita feitas portanto contudo porém porem mesmos mesmas outrora através atraves tanto quer
dentro fora lado parte partes caso casos questão questao ponto pontos termos facto factos maneira sido estar estado
seus sua delas deles dela dele neste nesta nesse nessa naquele naquela num numa desta deste dessa desse daquele daquela
também tambem cujo cuja cujos cujas ser sendo tendo havendo pela per vossas vossos mui senhor senhores câmara camara
assembleia assemblea nacional sessão sessao diário diario n.º muito-bem algo aliás alias certo certa certos certas
""".split())
tok_re = re.compile(r"[a-zà-úç]+(?:-[a-zà-úç]+)?|1[0-9]{3}")

def toks(text):
    return [w for w in tok_re.findall(text.lower())]

def nk(w): return strip_acc(w)

# ------------------------------------------------------------------ corpus word frequencies
print("corpus pass", flush=True)
corp = Counter(); corp_p = {p: Counter() for p, a, b in PERIODS}; disp = defaultdict(Counter)
year_tok = Counter(); leg_tok = Counter(); period_tok = Counter()
for d in docs:
    t = clean_text(open(f"{RAW}/{d['k']}.txt", encoding="utf-8").read())
    ws = toks(t)
    ks = [nk(w) for w in ws]
    c = Counter(ks); corp.update(c); corp_p[period(d["leg"])].update(c)
    for w, k_ in zip(ws[::7], ks[::7]): disp[k_][w] += 1   # sample for display forms
    year_tok[d["date"][:4]] += d["tokens"]; leg_tok[d["leg"]] += d["tokens"]; period_tok[period(d["leg"])] += d["tokens"]
def show(k_):
    if k_ in disp and disp[k_]: return disp[k_].most_common(1)[0][0]
    return k_

# ------------------------------------------------------------------ time series
years = sorted(year_tok)
H = [p for p in PR if p["cls"] == "hist"]
def focus(p, w=300):
    rs = sorted((max(0, t["s"] - w), min(len(p["text"]), t["e"] + w)) for t in p["terms"] if t["final"] == "hist")
    out = []
    for a, b in rs:
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return " … ".join(p["text"][a:b] for a, b in out)
for p in H: p["focus"] = focus(p)
def occ_iter(ps, cls):
    for p in ps:
        for t in p["terms"]:
            if t["final"] == cls: yield p, t
ys = {y: Counter() for y in years}
for p in PA:
    y = p["date"][:4]
    for t in p["terms"]:
        ys[y][t["final"] + "_occ"] += 1
    ys[y][p["cls"] + "_pass"] += 1
docs_with = defaultdict(set)
for p in PR: docs_with[(p["date"][:4], p["cls"])].add(p["k"])
year_docs = Counter(d["date"][:4] for d in docs)
series = []
for y in years:
    r = dict(y=int(y), tokens=year_tok[y], docs=year_docs[y])
    for c in ("hist", "topo", "regime", "other"):
        r[c] = ys[y][c + "_occ"]; r[c + "_pass"] = ys[y][c + "_pass"]
        r[c + "_pm"] = round(ys[y][c + "_occ"] / year_tok[y] * 1e6, 2)
    r["hist_docs"] = len(docs_with[(y, "hist")])
    series.append(r)

legs = []
for L in range(1, 12):
    ps = [p for p in PR if p["leg"] == L and p["cls"] == "hist"]
    n = sum(1 for p in ps for t in p["terms"] if t["final"] == "hist")
    legs.append(dict(leg=LEG_ROMAN[L], years=LEG_YEARS[L], tokens=leg_tok[L], docs=sum(1 for d in docs if d["leg"] == L),
                     hist=n, hist_pass=len(ps), hist_docs=len({p["k"] for p in ps}), pm=round(n / leg_tok[L] * 1e6, 2)))

months = Counter(int(p["date"][5:7]) for p in H)
months_docs = Counter(int(d["date"][5:7]) for d in docs)
month_series = [dict(m=m, hist_pass=months[m], docs=months_docs[m]) for m in range(1, 13)]
# around 1 December
near = Counter()
for p in H:
    m, d_ = int(p["date"][5:7]), int(p["date"][8:10])
    if (m == 11 and d_ >= 20) or (m == 12 and d_ <= 12): near["20 nov–12 dez"] += 1
    else: near["resto do ano"] += 1
docs_near = sum(1 for d in docs if (d["date"][5:7] == "11" and int(d["date"][8:10]) >= 20) or (d["date"][5:7] == "12" and int(d["date"][8:10]) <= 12))

# categories by year / period
cat_year = defaultdict(Counter); cat_period = defaultdict(Counter); term_counts = defaultdict(Counter)
for p, t in occ_iter(PR, "hist"):
    cat_year[t["cat"]][p["date"][:4]] += 1; cat_period[t["cat"]][period(p["leg"])] += 1
    term_counts[t["tid"]][period(p["leg"])] += 1
cand_counts = Counter(t["tid"] for p in PA for t in p["terms"])
terms_tbl = []
for i, lab, cat, rx, amb in LEX:
    tc = term_counts[i]
    terms_tbl.append(dict(tid=i, lab=lab, cat=cat, amb=amb, cand=cand_counts[i], hist=sum(tc.values()), topo=sum(1 for p in PR for t in p["terms"] if t["tid"] == i and t["final"] == "topo"),
                          by=[tc[p] for p, a, b in PERIODS]))
terms_tbl.sort(key=lambda r: -r["hist"])

# senses of the word 'restauração'
senses = defaultdict(Counter)
for p in PA:
    for t in p["terms"]:
        if t["tid"] == "restauracao": senses[period(p["leg"])][t["final"]] += 1
sense_tbl = [dict(period=pn, **{c: senses[pn][c] for c in ("hist", "regime", "other", "topo")}) for pn, a, b in PERIODS]

# speakers
spk = defaultdict(list)
for i, p in enumerate(H):
    s = p["speaker"]
    s = re.sub(r"^(?:Deputado\s+)", "", s)
    if not s or len(s) > 60: s = "(sem orador identificado)"
    spk[s].append(p["date"])
spk2 = defaultdict(list); names = defaultdict(Counter)
for s_, v in spk.items():
    kk = strip_acc(s_).lower().replace("sr. ", "").strip(); spk2[kk] += v; names[kk][s_] += len(v)
speakers = sorted([dict(name=names[k].most_common(1)[0][0], n=len(v), first=min(v)[:4], last=max(v)[:4]) for k, v in spk2.items()], key=lambda r: -r["n"])

# ------------------------------------------------------------------ keyness (Dunning log-likelihood)
def ll(a, b, c, d):
    E1 = c * (a + b) / (c + d); E2 = d * (a + b) / (c + d)
    v = 0
    if a: v += a * math.log(a / E1)
    if b: v += b * math.log(b / E2)
    return 2 * v
def keyness(ps, ref, topn=80, minf=4):
    tgt = Counter()
    for p in ps: tgt.update(nk(w) for w in toks(p["focus"]))
    c = sum(tgt.values()); d = sum(ref.values()) - c
    rows = []
    for w, a in tgt.items():
        if a < minf or w in STOP or nk(w) in {nk(s) for s in ()} or len(w) < 3 and not w.isdigit(): continue
        if w.isdigit() and w not in ("1640", "1580", "1668", "1648", "1940", "1140", "1143", "1385", "1383", "1578", "1641", "1644", "1663", "1665"): continue
        b = max(0, ref[w] - a)
        if a / c <= b / max(1, d): continue
        rows.append((ll(a, b, c, d), w, a))
    rows.sort(reverse=True)
    return [dict(w=show(w), k=round(g, 1), f=a) for g, w, a in rows[:topn]], c
STOPN = {nk(s) for s in STOP}
STOP = STOPN
key_all, ntok_h = keyness(H, corp)
key_period = {pn: keyness([p for p in H if period(p["leg"]) == pn], corp_p[pn], 45, 3)[0] for pn, a, b in PERIODS}

# collocates around the core words (±8 tokens)
CORE = re.compile(r"^(?:restauracao|restauradores?|1640|dezembro|independencia)$")
coll = Counter(); core_n = 0
for p in H:
    ks = [nk(w) for w in toks(p["focus"])]
    for i, w in enumerate(ks):
        if CORE.match(w):
            core_n += 1
            for x in ks[max(0, i - 8):i] + ks[i + 1:i + 9]:
                if x not in STOP and len(x) > 2 and not CORE.match(x): coll[x] += 1
N = sum(corp.values())
coll_rows = []
for w, a in coll.items():
    if a < 4: continue
    exp = corp[w] / N * core_n * 16
    pmi = math.log2(a / exp) if exp > 0 else 0
    coll_rows.append(dict(w=show(w), f=a, pmi=round(pmi, 2), ll=round(ll(a, max(0, corp[w] - a), core_n * 16, N), 1)))
coll_rows.sort(key=lambda r: -r["ll"])
collocates = coll_rows[:40]

# lexical fields
FIELDS = {
    "Providência e fé": r"deus|providencia|milagre|virgem|padroeira|fe|igreja|santa|santo|divina|divino|cristo|catolic\w*|cruz|oracao|ceu|cristan\w*|imaculada",
    "Pátria e Nação": r"patria|nacao|nacionalidade|patriot\w*|lusitan\w*|raca|povo|portugalidade",
    "Independência e liberdade": r"independencia|soberania|liberdade|libertacao|libert\w*|autonomia|jugo|cativeiro|usurpa\w*|dominio|dominacao|opressao",
    "Espanha e Castela": r"espanha|espanhol\w*|castela|castelhan\w*|filipe|filipes|filipin\w*|iberic\w*|iberismo|madrid|peninsula|peninsular",
    "Guerra e heroísmo": r"guerra|batalha|batalhas|exercito|soldados?|armas|vitoria|vitorias|combate|sangue|heroi|herois|heroic\w*|bravura|valor",
    "Monarquia e dinastia": r"rei|reis|rainha|dinastia|braganca|coroa|monarquia|monarc\w*|trono|aclamacao|aclamad\w*|duque|principe|realeza",
    "Império e Ultramar": r"imperio|ultramar|ultramarin\w*|colonia|colonias|colonial|angola|mocambique|india|brasil|africa|guine|timor|territorios",
    "Regime e Estado Novo": r"salazar|regime|ressurgimento|carmona|situacao|governo|governos",
    "Comemoração e memória": r"comemora\w*|centenario|centenarios|celebra\w*|festa|festas|homenagem|memoria|monumento|feriado|aniversario|evoca\w*|tradicao|tradicoes",
    "Juventude e educação": r"mocidade|juventude|escola|escolas|ensino|liceu|liceus|estudantes?|educacao|criancas|rapazes|professor\w*",
}
FRX = {f: re.compile(r"\b(?:" + r + r")\b") for f, r in FIELDS.items()}
fields = []
for pn, a, b in PERIODS:
    hp = " ".join(norm(p["focus"]) for p in H if period(p["leg"]) == pn)
    nt = max(1, len(re.findall(r"[a-z]+", hp)))
    row = dict(period=pn, tokens=nt)
    for f, rx in FRX.items():
        n = len(rx.findall(hp))
        base = sum(corp_p[pn][w] for w in corp_p[pn] if rx.fullmatch(w)) / period_tok[pn]
        row[f] = dict(per10k=round(n / nt * 1e4, 1), ratio=round((n / nt) / base, 2) if base else None)
    fields.append(row)

# co-occurrence network of key terms in hist passages
net_words = [nk(r["w"]) for r in key_all[:60] if not r["w"].isdigit() or r["w"] in ("1640", "1580", "1668")][:46]
pres = [set(nk(w) for w in toks(p["focus"])) & set(net_words) for p in H]
cooc = Counter()
for s in pres:
    s = sorted(s)
    for i in range(len(s)):
        for j in range(i + 1, len(s)): cooc[(s[i], s[j])] += 1
df = Counter(w for s in pres for w in s); NP = len(pres)
edges = []
for (a_, b_), n in cooc.items():
    if n < 4: continue
    pmi = math.log2(n * NP / (df[a_] * df[b_]))
    if pmi > 0.35: edges.append((a_, b_, n, pmi))
edges.sort(key=lambda e: -e[2] * e[3]); edges = edges[:140]
import networkx as nx
G = nx.Graph()
for w in net_words: G.add_node(w)
for a_, b_, n, pmi in edges: G.add_edge(a_, b_, weight=n * pmi)
G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
pos = nx.spring_layout(G, seed=4, k=0.55, weight="weight", iterations=300)
comm = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
cid = {n: i for i, c in enumerate(comm) for n in c}
network = dict(nodes=[dict(id=n, w=show(n), x=round(float(pos[n][0]), 4), y=round(float(pos[n][1]), 4), df=df[n], c=cid[n]) for n in G],
               edges=[dict(a=a_, b=b_, n=n, pmi=round(pmi, 2)) for a_, b_, n, pmi in edges if a_ in G and b_ in G])

# ------------------------------------------------------------------ semantic clustering of passages
print("embedding passages", flush=True)
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
import umap
m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", cache_folder=MODELS)
m.max_seq_length = 256
texts = [re.sub(r"\s+", " ", p["focus"]) for p in H]
EH = m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
best = None
for k in range(5, 11):
    km = KMeans(k, n_init=10, random_state=0).fit(EH)
    s = silhouette_score(EH, km.labels_, metric="cosine")
    if best is None or s > best[0]: best = (s, k, km)
sil, K, km = best
xy = umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=42).fit_transform(EH)
docs_cl = [" ".join(nk(w) for w in toks(texts[i]) if nk(w) not in STOP and len(w) > 3 and not w.isdigit() and "-" not in w) for i in range(len(H))]
cl_docs = [" ".join(d for d, l in zip(docs_cl, km.labels_) if l == c) for c in range(K)]
tv = TfidfVectorizer(min_df=1, sublinear_tf=True, tokenizer=str.split, token_pattern=None, lowercase=False); Tm = tv.fit_transform(cl_docs); vocab = np.array(tv.get_feature_names_out())
clusters = []
for c in range(K):
    row = Tm[c].toarray()[0]; top = vocab[row.argsort()[::-1][:8]]
    idx = [i for i in range(len(H)) if km.labels_[i] == c]
    cen = km.cluster_centers_[c]; rep = max(idx, key=lambda i: float(EH[i] @ cen))
    byp = Counter(period(H[i]["leg"]) for i in idx)
    clusters.append(dict(c=c, n=len(idx), top=[show(w) for w in top], rep=rep, by=[byp[p] for p, a, b in PERIODS]))
CLN = json.load(open(f"{ANN}/cluster_names.json")) if os.path.exists(f"{ANN}/cluster_names.json") else {}
CLS = json.load(open(f"{ANN}/cluster_short.json"))["short"] if os.path.exists(f"{ANN}/cluster_short.json") else {}
for c in clusters: c["name"] = CLN.get(str(c["c"]), ""); c["short"] = CLS.get(str(c["c"]), "")
json.dump([dict(c=c["c"], n=c["n"], top=c["top"], reps=[texts[i][:400] for i in sorted([i for i in range(len(H)) if km.labels_[i] == c["c"]], key=lambda i: -float(EH[i] @ km.cluster_centers_[c["c"]]))[:4]]) for c in clusters],
          open(f"{ROOT}/meta/cluster_reps.json", "w"), ensure_ascii=False, indent=1)
cl_assign = [dict(x=round(float(xy[i][0]), 3), y=round(float(xy[i][1]), 3), c=int(km.labels_[i])) for i in range(len(H))]

# ------------------------------------------------------------------ word2vec (diachronic)
w2v, drift, semmap = None, [], []
if os.path.exists(f"{ROOT}/w2v/1961–1974.model"):
    from gensim.models import Word2Vec
    full = Word2Vec.load(f"{ROOT}/w2v/full.model")
    pm = {pn: Word2Vec.load(f"{ROOT}/w2v/{pn}.model") for pn, a, b in PERIODS}
    SEEDS = ["restauracao", "restauradores", "1640", "djoao_iv", "primeiro_dezembro", "independencia", "castela", "filipes", "conjurados", "aclamacao", "braganca", "patria"]
    def nb(model, w, n=12):
        if w not in model.wv: return []
        return [dict(w=show(x) if x in disp else x.replace("_", " "), s=round(float(s), 3)) for x, s in model.wv.most_similar(w, topn=n * 3)
                if not x.isdigit() or x in ("1640", "1580", "1668", "1648", "1940")][:n]
    w2v = dict(full={w: nb(full, w) for w in SEEDS}, periods={pn: {w: nb(pm[pn], w) for w in SEEDS} for pn, a, b in PERIODS})
    # alignment (orthogonal Procrustes onto last period) and drift
    def align(base, other, words):
        A = np.array([other.wv[w] for w in words]); B = np.array([base.wv[w] for w in words])
        A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
        u, _, vt = np.linalg.svd(A.T @ B); return u @ vt
    common = [w for w, _ in corp.most_common(30000) if all(w in pm[p].wv for p, a, b in PERIODS)]
    ref = pm[PERIODS[-1][0]]
    R = {pn: align(ref, pm[pn], common) for pn, a, b in PERIODS}
    def vec(pn, w):
        v = pm[pn].wv[w] @ R[pn]; return v / np.linalg.norm(v)
    drift = []
    for w in ["restauracao", "restauradores", "independencia", "patria", "imperio", "ultramar", "castela", "espanha", "braganca", "dezembro", "1640", "soberania", "nacao", "ressurgimento"]:
        if all(w in pm[p].wv for p, a, b in PERIODS):
            v = [vec(p, w) for p, a, b in PERIODS]
            drift.append(dict(w=show(w), d12=round(1 - float(v[0] @ v[1]), 3), d23=round(1 - float(v[1] @ v[2]), 3), d13=round(1 - float(v[0] @ v[2]), 3)))
    # semantic map: union of neighbours of the core seeds in the full model
    mapw = []
    for s in ["restauracao", "restauradores", "1640", "djoao_iv", "independencia", "castela", "primeiro_dezembro"]:
        if s in full.wv:
            mapw.append((s, s)); mapw += [(x, s) for x, _ in full.wv.most_similar(s, topn=14) if not x.isdigit() or x in ("1640", "1580", "1668")]
    seen = set(); mw = []
    for w, s in mapw:
        if w not in seen: seen.add(w); mw.append((w, s))
    from sklearn.decomposition import PCA
    V = np.array([full.wv[w] for w, s in mw]); V = V / np.linalg.norm(V, axis=1, keepdims=True)
    xy2 = umap.UMAP(n_neighbors=8, min_dist=0.4, metric="cosine", random_state=1).fit_transform(V)
    semmap = [dict(w=(show(w) if w in disp else w.replace("_", " ")).replace("djoao iv", "D. João IV").replace("primeiro dezembro", "1.º de Dezembro"),
                   seed=s, x=round(float(xy2[i][0]), 3), y=round(float(xy2[i][1]), 3), core=(w == s)) for i, (w, s) in enumerate(mw)]

# ------------------------------------------------------------------ passages for the table
docmap = {d["k"]: d for d in docs}
PR_out = []
for i, p in enumerate(PR):
    d = docmap[p["k"]]; pg = pages.get(str(i), {})
    u = d["url"] + (f"/{pg['page']}" if pg.get("page") else "")
    q = p["text"][p["terms"][0]["s"]:p["terms"][0]["e"]]
    PR_out.append(dict(i=i, date=p["date"], leg=LEG_ROMAN[p["leg"]], num=d["num"], sess=d["sess"], url="https://debates.parlamento.pt" + u,
                       q=q, page=pg.get("page"), pok=pg.get("ok", False), sp=re.sub(r"^Deputado\s+", "", p["speaker"])[:60], cls=p["cls"],
                       zs=round(p["zs"], 2), text=re.sub(r"\s+", " ", p["text"]),
                       t=[[t["s"], t["e"], t["tid"], t["final"], t["src"]] for t in p["terms"]]))
# re-map term offsets after whitespace collapsing
for r, p in zip(PR_out, PR):
    raw = p["text"]; mp = []; j = 0; prev_space = False
    collapsed = []
    for ch in raw:
        if ch.isspace():
            if not prev_space: collapsed.append(" "); mp.append(len(collapsed) - 1)
            else: mp.append(len(collapsed) - 1)
            prev_space = True
        else:
            collapsed.append(ch); mp.append(len(collapsed) - 1); prev_space = False
    mp.append(len(collapsed))
    r["t"] = [[mp[s], mp[min(e, len(raw))] if e < len(raw) else len(collapsed), tid, f, src] for s, e, tid, f, src in r["t"]]
    r["text"] = "".join(collapsed)
cluster_of = {}
hi = 0
for i, p in enumerate(PR):
    if p["cls"] == "hist": cluster_of[i] = cl_assign[hi]["c"]; cl_assign[hi]["i"] = i; hi += 1
for r in PR_out: r["c"] = cluster_of.get(r["i"], -1)

cv = occinfo["cv"]
data = dict(
    corpus=dict(docs=len(docs), pages=sum(d["pages"] for d in docs), tokens=sum(d["tokens"] for d in docs),
                first=min(d["date"] for d in docs), last=max(d["date"] for d in docs)),
    counts=dict(hist_pass=len(H), hist_occ=sum(1 for _ in occ_iter(PR, "hist")), hist_docs=len({p["k"] for p in H}),
                topo_pass=sum(1 for p in PR if p["cls"] == "topo"), cand_pass=len(PA), cand_occ=sum(len(p["terms"]) for p in PA),
                regime_occ=sum(1 for p in PA for t in p["terms"] if t["final"] == "regime"),
                src=Counter(t["src"] for p in PA for t in p["terms"] if t["final"] == "hist"),
                near=near, docs_near=docs_near),
    cv={k: v for k, v in cv.items() if isinstance(v, dict)},
    series=series, legs=legs, months=month_series, cat_year={c: dict(cat_year[c]) for c in CATEGORIES},
    cat_period={c: [cat_period[c][p] for p, a, b in PERIODS] for c in CATEGORIES}, categories=CATEGORIES,
    periods=[p for p, a, b in PERIODS], period_tokens=[period_tok[p] for p, a, b in PERIODS],
    terms=terms_tbl, senses=sense_tbl, speakers=speakers[:30], keyness=key_all, keyness_period=key_period,
    collocates=collocates, fields=fields, field_names=list(FIELDS), network=network,
    clusters=dict(k=K, sil=round(float(sil), 3), info=clusters, pts=cl_assign),
    w2v=w2v, drift=drift, semmap=semmap,
    issues=[[d["date"], sum(1 for p in H if p["k"] == d["k"]), sum(1 for p in PR if p["k"] == d["k"] and p["cls"] == "topo"), d["num"], d["url"]]
            for d in sorted(docs, key=lambda d: (d["date"], d["num"]))],
    lex={i: [lab, cat] for i, lab, cat, rx, amb in LEX},
    review=dict(overrides=len(json.load(open(f"{ANN}/overrides.json"))) if os.path.exists(f"{ANN}/overrides.json") else 0),
)
json.dump(data, open(f"{OUT}/data.json", "w"), ensure_ascii=False, separators=(",", ":"))
json.dump(PR_out, open(f"{OUT}/passages.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("ok", len(H), "hist passages; K", K, "sil", round(float(sil), 3))
