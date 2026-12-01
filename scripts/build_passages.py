"""Merge rule/model labels + manual review overrides into the final set of passages."""
import json, sys, os, re
from collections import Counter
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *

C = json.load(open(f"{ROOT}/meta/candidates.json"))
O = json.load(open(f"{ROOT}/meta/occ.json"))["occ"]
OV = json.load(open(f"{ANN}/overrides.json")) if os.path.exists(f"{ANN}/overrides.json") else {}
if "--strict" in sys.argv or os.environ.get("STRICT") == "1":
    OV.update(json.load(open(f"{ANN}/overrides_strict.json")))
LAB = {i: (lab, cat) for i, lab, cat, rx, amb in LEX}

by_p = {}
for o in O:
    p = C[o["pi"]]
    okey = f"{p['k']}|{p['a'] + o['s'] + 0}|{o['tid']}"
    tt = [t for t in p["terms"] if t[0] == o["tid"]]
    final = o["final"]; src = o["src"]
    # overrides are keyed on the absolute offset of the term
    for tid, s, e in p["terms"]:
        pass
    by_p.setdefault(o["pi"], []).append(o)

passages = []
stats = Counter()
for pi, os_ in by_p.items():
    p = C[pi]
    terms = []
    # occurrences are created in the same order as p['terms']
    for (tid, s, e), o in zip(p["terms"], os_):
        okey = f"{p['k']}|{p['a'] + s}|{tid}"
        final, src = o["final"], o["src"]
        if okey in OV:
            final, src = OV[okey], "revisão"
        stats[(final, src)] += 1
        terms.append(dict(tid=tid, s=s, e=e, final=final, src=src, p=round(o["p_hist"], 3), zs=round(o["zs"], 3),
                          lab=LAB[tid][0], cat=LAB[tid][1]))
    finals = {t["final"] for t in terms}
    if "hist" in finals: cls = "hist"
    elif "topo" in finals: cls = "topo"
    elif "regime" in finals: cls = "regime"
    else: cls = "other"
    passages.append(dict(k=p["k"], date=p["date"], leg=p["leg"], a=p["a"], b=p["b"], rel=p["rel"], speaker=p["speaker"],
                         text=p["text"], terms=terms, cls=cls, zs=max(t["zs"] for t in terms)))
passages.sort(key=lambda x: (x["date"], x["k"], x["a"]))
json.dump(passages, open(f"{ROOT}/meta/passages_all.json", "w"), ensure_ascii=False)
rel = [p for p in passages if p["cls"] in ("hist", "topo")]
json.dump(rel, open(f"{ROOT}/meta/passages.json", "w"), ensure_ascii=False)
print("passages", Counter(p["cls"] for p in passages))
print("terms", stats)
