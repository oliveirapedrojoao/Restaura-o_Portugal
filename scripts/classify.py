"""Disambiguation of candidate occurrences.
1) high-precision rules give weak labels (hist / regime / other);
2) every occurrence window is embedded with a multilingual sentence transformer;
3) a logistic-regression classifier trained on the weak labels decides the unlabeled ones;
4) a zero-shot similarity to prototype sentences about 1640 is stored for every passage."""
import json, re, sys, os
STRICT = "--strict" in sys.argv or os.environ.get("STRICT") == "1"
import numpy as np
from collections import Counter
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report

C = json.load(open(f"{ROOT}/meta/candidates.json"))
AMB = {i: amb for i, lab, cat, rx, amb in LEX}
W = 230
STRONG = re.compile(r"1\s?640|joao\s+(?:iv|lv|1v|4\.?\s?o)\b|castel(?:a\b|han)|filip(?:e|in)|conjurad|aclamaca|"
                    r"miguel\s+de\s+vasconcel|antao\s+(?:vaz\s+)?de\s+almada|pinto\s+ribeiro|montes\s+claros|ameixial|"
                    r"1\s?668|guerra\s+da\s+restauracao|sessenta\s+anos|restauracao\s+da\s+(?:nossa\s+)?independencia|"
                    r"dominacao\s+espanhola|dominio\s+espanhol|linhas\s+de\s+elvas|luisa\s+de\s+gusmao|restauradores\s+de\s+1|"
                    r"(?:reconquist|recuper|readquir|restaur)\w*\s+(?:a\s+|da\s+)?(?:nossa\s+)?independencia\s+(?:nacional|de\s+portugal|portuguesa)|"
                    r"(?:reconquistamos|recuperamos|readquirimos|restauramos)\s+(?:a\s+)?(?:nossa\s+)?independencia|conjuracao|palacio\s+dos\s+almadas|"
                    r"portugal\s+restaurado|el.rei\s+restaurador|o\s+restaurador\b|conjuracao\s+de\s+1\s?640")
HISTP = re.compile(r"(?:guerras?|campanhas?|lutas?|batalhas?|epoca|periodo|seculo|tempos?|herois|soldados|espirito|ciclo|cronista|"
                   r"centenari\w*|tricentenario|aniversario|comemora\w*|festas?|feriado)\s+(?:\w+\s+){0,5}" + (r"(?:da|a|e)\s+restauracao(?!\s+(?:nacional|d[oa]s?\s+(?:diocese|bispado|comarca|concelho|sua|seu)|social|economica|financeira))" if STRICT else r"(?:da\s+|a\s+)?restauracao(?!\s+(?:nacional|d[oa]s?\s+(?:diocese|bispado|comarca|concelho)))") + "|"
                   r"(?:fundacao|nacionalidade)\s+e\s+(?:a\s+|o\s+)?(?:da\s+)?(?:sua\s+)?restauracao|"
                   r"restauracao\s+(?:da\s+(?:nossa\s+|plenitude\s+da\s+(?:sua\s+)?)?independencia|de\s+portugal|de\s+1\s?640|e\s+(?:da\s+)?(?:sucessao|guerra))|"
                   r"(?:desde|depois\s+da|apos\s+a|antes\s+da|com\s+a|na)\s+restauracao\s*(?:,|\.|;|e\s+(?:a|da|na)\s+(?:guerra|sucessao))")
TOPO = re.compile(r"rossio|rotunda|metropolitano|tune(?:l|is)|escalao|baixa\b|avenida|martim\s+moniz|entrecampos|areeiro|alvalade|"
                  r"corpo\s+santo|estacao|cinema|eden|transito|trafego|taxis|autocarro|electrico|carris|campo\s+das\s+cebolas|"
                  r"praca|largo|elevador|gloria|chiado|marques\s+de\s+pombal|linha|linhas\s+[a-z]+-|percurso|paragem")
MAT = re.compile(r"(?:obras?|trabalhos?|construcao|reparacao|conservacao|reconstrucao|beneficiacao|reintegracao|consolidacao|limpeza)"
                 r"\s*,?\s+(?:\w+\s+){0,3}restauracao|restauracao\s+(?:e\s+\w+\s+)?(?:\w+\s+){0,1}(?:d[aoe]s?\s+)?(?:igreja|templo|capela|convento|"
                 r"mosteiro|se\b|castelo|monumento|edificio|imove|paco|palacio|casa\b|predio|solo|terras?|florest|pinha|vinha|olival|"
                 r"marinha|frota|navio|estrada|ponte|porto|pintura|quadro|azulejo|retabulo|talha|orgao|tecto|muralha|torre|fortaleza|"
                 r"igrejas|monumentos|edificios|castelos|imoveis|pacos|palacios|cidade|bairro|teatro|museu|biblioteca|hospital|faculdade|"
                 r"universidade|escola|liceu|instituto|servico|servicos|carreira|categoria|lugar|lugares|quadro|cargo|freguesia|concelho|comarca|"
                 r"tribunal|julgado|diocese|ordem\s+de|feira|festa|costume|tradicao|industria|pesca|lavoura|vinho|gado|raca)")
REG = re.compile(r"restaurac\w*\s+(?:\w+\s+){0,1}(?:financeira|economica|das\s+financas|nacional|moral|social|politica|da\s+economia|"
                 r"do\s+credito|da\s+moeda|da\s+ordem|da\s+autoridade|do\s+estado|da\s+nacao|do\s+pais|da\s+disciplina|dos\s+valores|"
                 r"da\s+familia|agricola|industrial|da\s+agricultura|da\s+vida|do\s+prestigio|das\s+instituicoes|portuguesa)|"
                 r"restaurador\w*\s+(?:\w+\s+){0,1}(?:das\s+financas|da\s+nacao|do\s+pais|da\s+ordem|do\s+estado)")
DATE_NEG = re.compile(r"de\s+dezembro\s+(?:de\s+|do\s+ano\s+de\s+)?(?:1[89]\d\d|19\d\d|\d\d\b|cada\s+ano|corrente|proximo|findo|ultimo)")


def rule(tid, win_n, t0, t1, orig, year=0):
    """Return weak label or None. win_n: normalised window; t0,t1: term span inside it."""
    ctx = win_n[:t0] + " " * (t1 - t0) + win_n[t1:]  # anchors must lie outside the term itself
    term = win_n[t0:t1]
    after = win_n[t1:t1 + 40]
    strong = STRONG.search(ctx) is not None
    if tid == "praca_rest":
        return "topo"
    if tid == "monumento_rest":
        return "hist"
    if not AMB[tid]:
        return "hist"
    if tid in ("y1640", "y1648", "y1580", "y1668"):
        if re.match(r"\s*(?:diario\s+das\s+sessoes|000\b|t\b|t\)|contos|kg|hectares|\$)", win_n[t1:t1 + 25]) or \
           re.search(r"(?:sessoes\s*[-—]?\s*n\.\s?o\s*\d+\s*|\bi?p\.\s*|pag\.\s*|paginas?\s+)$", win_n[max(0, t0 - 30):t0]):
            return "other"
    if tid == "rev1640" and re.search(r"1\s?640", term):
        return "hist"
    if tid == "rev1640" and not strong:
        if re.search(r"(?:\d+|cinco|oito)\s+de\s+dezembro|dezembro\s+(?:de\s+|do\s+)?19\d\d|dezembro\s+(?:ultimo|passado|findo|corrente)|sidonio|1917|diplomatica", win_n):
            return "other"
    if tid == "dia_indep" and not strong and re.search(r"brasil|brasileir|india|congo|estados\s+unidos|americ", ctx):
        return "other"
    if tid in ("y1648", "y1580", "y1668"):
        if re.search(r"artigo|art\.|n\.\s?o\s*$|lei\s+n|decreto", win_n[max(0, t0 - 25):t0]) or re.search(r"^\s?\.?\s?o\b", win_n[t1:t1 + 4]):
            return "other"
        if re.search(r"vestefalia|westfalia|westphalia|trinta\s+anos|ternate", ctx): return "other"
        anc = {"y1648": r"angola|luanda|salvador|correia\s+de\s+sa|reconquist|restaura|benguela|sao\s+tome|holand",
               "y1580": r"independencia|filip|castel|espanh|alcacer|sebastiao|cardeal|crise|dinast|prior\s+do\s+crato|perd|1\s?640|dominio|dominacao",
               "y1668": r"paz|tratado|espanha|castela|restaura|independencia|guerra"}[tid]
        if re.search(anc, ctx): return "hist"
        if len(re.findall(r"\d", win_n[max(0, t0 - 25):t1 + 25])) > 10: return "other"
        return None
    if tid == "comem_centenarias":
        if 1937 <= year <= 1943 or re.search(r"fundacao|restauracao|1\s?940|1\s?640|1\s?140|independencia|duplo", ctx): return "hist"
        return "other"
    if tid == "tricentenario":
        if strong or re.search(r"restauracao|angola|luanda|1\s?648|1\s?640|independencia|joao\s+iv|1\s?646", ctx): return "hist"
        return "other"
    if tid in ("perda_indep", "rec_indep", "uniao_iberica"):
        if strong or re.search(r"1\s?580|1\s?640|filip|castel|espanh|alcacer|sebastiao|restaura|dominio|dominacao|cardeal|1\s?578", ctx): return "hist"
        return "other"
    if tid == "y1640":
        near = win_n[max(0, t0 - 25):t1 + 25]
        if len(re.findall(r"\d", near)) > 10 or re.search(r"\$|contos|\d\s*$", win_n[max(0, t0 - 4):t0]):
            return "other"
        if re.search(r"(?:de|em|desde|ano|anos|seculo|revolucao|restauracao|dezembro|movimento)\s+(?:de\s+)?$", win_n[max(0, t0 - 25):t0]):
            return "hist"
        return None
    if tid == "dez1":
        if re.match(r"\s*de\s+dezembro\s+de\s+1\s?640", win_n[t0 + 1:t1 + 20]) or re.search(r"dezembro\s+de\s+1\s?640", win_n[t0:t1 + 20]):
            return "hist"
        if DATE_NEG.search(win_n[t0:t1 + 30]):
            return "other"
        if strong: return "hist"
        if STRICT:
            nxt = win_n[t1:t1 + 25]
            if re.match(r"\s*(?:de\s+|do\s+|da\s+)?(?:19\d\d|18\d\d|ano|mes|corrente|seguinte|cada)|\s*(?:a|e|ate)\s+\d", nxt):
                return "other"
            if re.search(r"(?:festas?|comemora\w*|celebra\w*|cerimonias?|aniversario|feriado|efemeride|data\s+(?:gloriosa|historica|nacional|patriotica))\s+(?:\w+\s+){0,2}(?:do\s+|o\s+)?$", win_n[max(0, t0 - 45):t0]):
                return "hist"
            return None
        if re.search(r"(?:festas?|comemora\w*|celebra\w*|dia|data|cerimonias?|aniversario|feriado|efemeride|o|do|ao|no|pelo)\s+(?:\w+\s+){0,2}$", win_n[max(0, t0 - 40):t0]) \
           and not re.match(r"\s*(?:de\s+)?(?:19\d\d|18\d\d)", win_n[t1:t1 + 12]):
            return "hist"
        return None
    if tid == "restauradores":
        o_term = orig[t0:t1]
        if re.search(r"monumento\s+(?:aos|dos)\s+$", win_n[max(0, t0 - 20):t0]): return "hist"
        if re.search(r"(?:praca|largo|estacao|avenida|zona|placa|cinema|teatro)\s+(?:aos|dos)\s+$", win_n[max(0, t0 - 25):t0]): return "topo"
        if strong: return "hist"
        if REG.search(win_n[max(0, t0 - 5):t1 + 60]) or re.search(r"restaurador\w*\s+(?:\w+\s+){0,2}(?:vida|financas|nacao|pais|ordem|estado|economia|credito|portugal\s+moderno)", win_n[t0:t1 + 50]):
            return "regime"
        if o_term[:1].islower() and not re.search(r"(?:os|aos|dos|pelos|nossos)\s+$", win_n[max(0, t0 - 8):t0]):
            return "other"   # adjective / art restorers
        if re.search(r"-\s?(?:rossio|rotunda|areeiro|entrecampos)|(?:rossio|rotunda|areeiro|sete\s+rios)\s?-", win_n[max(0, t0 - 25):t1 + 25]) or TOPO.search(ctx):
            return "topo"
        return None
    if tid == "restauracao":
        if strong: return "hist"
        if REG.search(win_n[max(0, t0 - 5):t1 + 60]): return "regime"
        if HISTP.search(win_n[max(0, t0 - 70):t1 + 60]): return "hist"
        if re.search(r"restauracao\s+d[oa]s?\s+(?:feriado|comarca|concelho|julgado|bispado|diocese|freguesia)", win_n[t0:t1 + 40]): return "other"
        if REG.search(win_n[max(0, t0 - 5):t1 + 60]): return "regime"
        if MAT.search(win_n[max(0, t0 - 60):t1 + 60]): return "other"
        return None
    if tid == "duque_braganca":
        if strong: return "hist"
        if re.search(r"(?:pacos?|palacios?)\s+(?:dos|do)\s+$", win_n[max(0, t0 - 15):t0]) or re.search(r"queda|cuanza|cachoeira|alteza|lugar.tenente|d\.\s?duarte|s\.\s?a\.\s?r|guimaraes", ctx):
            return "other"
        return None
    if tid == "casa_braganca":
        if strong: return "hist"
        return "other"
    if tid in ("conjurados", "vila_vicosa", "miguel_almeida", "uniao_iberica", "montes_claros"):
        if strong: return "hist"
        if tid == "conjurados" and re.search(r"conjura\w*\s+(?:internacional|comunista|subversiva|contra|de\s+madrid|que\s+veio)|(?:foi|ser|sido|esta|estao|for|seja|sejam|fica|ficam|parece|parecem|terem.se|ter.se)\s+conjurad", win_n):
            return "other"
        if tid == "vila_vicosa" and not re.search(r"restaura|dezembro|independencia|braganca|aclama|paco\s+ducal", ctx):
            return "other"
        return None
    if strong: return "hist"
    return None


# ---------------------------------------------------------------- build occurrences
occ = []
for pi, p in enumerate(C):
    t = p["text"]; nt = norm(t)
    for tid, s, e in p["terms"]:
        a = max(0, s - W); b = min(len(t), e + W)
        occ.append(dict(pi=pi, tid=tid, win=t[a:b], s=s - a, e=e - a,
                        cap=int(t[s:s + 1].isupper() and not re.search(r"[.:;!?»]\s*$", t[max(0, s - 3):s])),
                        lab=rule(tid, nt[a:b], s - a, e - a, t[a:b], int(p["date"][:4]))))
print("occurrences", len(occ), Counter(o["lab"] for o in occ))

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", cache_folder=MODELS)
model.max_seq_length = 160
texts = [re.sub(r"\s+", " ", o["win"]) for o in occ]
E = model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
np.save(f"{ROOT}/meta/occ_emb.npy", E)

tids = sorted(AMB)
def feats(i):
    o = occ[i]
    oh = np.zeros(len(tids)); oh[tids.index(o["tid"])] = 1
    nd = len(re.findall(r"\d", o["win"])) / max(1, len(o["win"]))
    return np.concatenate([E[i], oh * 0.5, [o["cap"], nd * 5]])
X = np.array([feats(i) for i in range(len(occ))])
y = np.array([o["lab"] or "" for o in occ])
L = y != ""
clf = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
pred_cv = cross_val_predict(clf, X[L], y[L], cv=cv)
rep = classification_report(y[L], pred_cv, output_dict=True, zero_division=0)
print(classification_report(y[L], pred_cv, zero_division=0))
clf.fit(X[L], y[L])
P = clf.predict_proba(X)
cls = list(clf.classes_)

# zero-shot prototypes (semantic similarity to the theme)
PROTO = ["A Restauração da independência de Portugal em 1 de Dezembro de 1640.",
         "Os conjurados de 1640 aclamaram D. João IV rei de Portugal, pondo fim ao domínio castelhano.",
         "Os Restauradores libertaram a Pátria do jugo espanhol dos Filipes.",
         "A Guerra da Restauração e as vitórias de Montes Claros, do Ameixial e das Linhas de Elvas.",
         "Comemoração do 1.º de Dezembro, dia da Restauração da Independência nacional."]
PE = model.encode(PROTO, normalize_embeddings=True)
zs = (E @ PE.T).max(1)

for i, o in enumerate(occ):
    o["p_hist"] = float(P[i][cls.index("hist")]); o["p_regime"] = float(P[i][cls.index("regime")]) if "regime" in cls else 0.0
    o["pred"] = cls[int(P[i].argmax())]
    o["final"] = o["lab"] or o["pred"]
    o["src"] = "regra" if o["lab"] else "modelo"
    o["zs"] = float(zs[i])
    del o["win"]
json.dump(dict(occ=occ, cv=rep, classes=cls), open(f"{ROOT}/meta/occ.json", "w"), ensure_ascii=False)
print("final", Counter((o["final"], o["src"]) for o in occ))
