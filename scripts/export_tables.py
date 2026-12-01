"""Export every intermediate and final result as tidy CSV/JSON tables for the repository (data/)."""
import json, csv, os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

REPO = sys.argv[1] if len(sys.argv) > 1 else str(BASE)
SITE = os.environ.get("SITE_DIR", SITE)
D = json.load(open(f"{SITE}/data.json"))
P = json.load(open(f"{SITE}/passages.json"))
for d in ["catalog", "lexicon", "annotations", "interim", "processed"]:
    os.makedirs(f"{REPO}/data/{d}", exist_ok=True)

def wcsv(path, rows, cols):
    with open(f"{REPO}/data/{path}", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([r.get(c, "") if isinstance(r, dict) else r[i] for i, c in enumerate(cols)])

# catalogue
wcsv("catalog/catalog.csv", CAT, ["leg", "sess", "num", "date", "pages", "url"])

docs = json.load(open(f"{ROOT}/meta/docs.json"))
wcsv("catalog/documents.csv", docs, ["k", "leg", "sess", "num", "date", "pages", "tokens", "chars", "url"])
# lexicon
wcsv("lexicon/lexicon.csv", [dict(id=i, label=l, category=c, regex=r, ambiguous=a) for i, l, c, r, a in LEX], ["id", "label", "category", "regex", "ambiguous"])
# annotations
# annotations already live in data/annotations (inputs, edited by hand)
# interim
shutil.copy(f"{ROOT}/meta/candidates.json", f"{REPO}/data/interim/candidates.json")
O = json.load(open(f"{ROOT}/meta/occ.json"))
C = json.load(open(f"{ROOT}/meta/candidates.json"))
rows = []
from collections import defaultdict
cnt = defaultdict(int)
for o in O["occ"]:
    p = C[o["pi"]]; j = cnt[o["pi"]]; cnt[o["pi"]] += 1
    tid, s, e = p["terms"][j]
    rows.append(dict(doc=p["k"], date=p["date"], leg=p["leg"], offset=p["a"] + s, term=tid, text=p["text"][s:e],
                     rule_label=o["lab"] or "", model_pred=o["pred"], p_hist=round(o["p_hist"], 4), p_regime=round(o["p_regime"], 4),
                     proto_sim=round(o["zs"], 4), label=o["final"], source=o["src"]))
wcsv("interim/occurrences.csv", rows, list(rows[0].keys()))
json.dump(O["cv"], open(f"{REPO}/data/processed/classifier_cv.json", "w"), indent=1)
# processed
wcsv("processed/passages.csv", [dict(id=p["i"], date=p["date"], legislature=p["leg"], issue=p["num"], session=p["sess"], class_=p["cls"],
     speaker=p["sp"], page=p["page"] or "", url=p["url"], cluster=p["c"] + 1 if p["c"] >= 0 else "",
     terms="|".join(sorted({t[2] for t in p["t"] if t[3] in ("hist", "topo")})), proto_sim=p["zs"], text=p["text"]) for p in P],
     ["id", "date", "legislature", "issue", "session", "class_", "speaker", "page", "url", "cluster", "terms", "proto_sim", "text"])
shutil.copy(f"{SITE}/passages.json", f"{REPO}/data/processed/passages.json")
S = D["series"]; wcsv("processed/series_by_year.csv", S, list(S[0].keys()))
wcsv("processed/by_legislature.csv", D["legs"], list(D["legs"][0].keys()))
wcsv("processed/by_month.csv", D["months"], ["m", "hist_pass", "docs"])
wcsv("processed/terms.csv", [dict(t, **{f"n_{p}": v for p, v in zip(D["periods"], t["by"])}) for t in D["terms"]],
     ["tid", "lab", "cat", "amb", "cand", "hist", "topo"] + [f"n_{p}" for p in D["periods"]])
wcsv("processed/senses_restauracao.csv", D["senses"], ["period", "hist", "regime", "other"])
wcsv("processed/speakers.csv", D["speakers"], ["name", "n", "first", "last"])
wcsv("processed/keyness_all.csv", D["keyness"], ["w", "k", "f"])
kp = [dict(period=p, **r) for p, v in D["keyness_period"].items() for r in v]
wcsv("processed/keyness_by_period.csv", kp, ["period", "w", "k", "f"])
wcsv("processed/collocates.csv", D["collocates"], ["w", "f", "ll", "pmi"])
fr = [dict(period=f["period"], field=n, per10k=f[n]["per10k"], ratio=f[n]["ratio"]) for f in D["fields"] for n in D["field_names"]]
wcsv("processed/lexical_fields.csv", fr, ["period", "field", "per10k", "ratio"])
wcsv("processed/categories_by_year.csv", [dict(category=c, year=y, n=n) for c, v in D["cat_year"].items() for y, n in sorted(v.items())], ["category", "year", "n"])
wcsv("processed/network_nodes.csv", D["network"]["nodes"], ["id", "w", "x", "y", "df", "c"])
wcsv("processed/network_edges.csv", D["network"]["edges"], ["a", "b", "n", "pmi"])
wcsv("processed/clusters.csv", [dict(cluster=c["c"] + 1, name=c.get("name", ""), short=c.get("short", ""), n=c["n"], top_words=" ".join(c["top"]),
     **{f"n_{p}": v for p, v in zip(D["periods"], c["by"])}) for c in D["clusters"]["info"]], ["cluster", "name", "short", "n", "top_words"] + [f"n_{p}" for p in D["periods"]])
wcsv("processed/semantic_map_points.csv", [dict(passage_id=p.get("i", ""), x=p["x"], y=p["y"], cluster=p["c"] + 1) for p in D["clusters"]["pts"]], ["passage_id", "x", "y", "cluster"])
wcsv("processed/issues.csv", [dict(date=r[0], hist_passages=r[1], topo_passages=r[2], issue=r[3], url="https://debates.parlamento.pt" + r[4]) for r in D["issues"]], ["date", "issue", "hist_passages", "topo_passages", "url"])
if D.get("w2v"):
    wr = [dict(model="global", word=w, rank=i + 1, neighbour=n["w"], similarity=n["s"]) for w, v in D["w2v"]["full"].items() for i, n in enumerate(v)]
    wr += [dict(model=p, word=w, rank=i + 1, neighbour=n["w"], similarity=n["s"]) for p, d in D["w2v"]["periods"].items() for w, v in d.items() for i, n in enumerate(v)]
    wcsv("processed/w2v_neighbours.csv", wr, ["model", "word", "rank", "neighbour", "similarity"])
    wcsv("processed/w2v_drift.csv", D["drift"], ["w", "d12", "d23", "d13"])
print("exported to", REPO)
