"""Human-in-the-loop helper: print occurrences decided by the model (or doubtful negatives) for manual review.
Usage: python scripts/review.py hist|neg [start] [end]
Add corrections to data/annotations/overrides.json as  "<doc>|<offset>|<term>": "hist|topo|regime|other"."""
import json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
from collections import defaultdict
C = json.load(open(f"{ROOT}/meta/candidates.json")); O = json.load(open(f"{ROOT}/meta/occ.json"))["occ"]
mode = sys.argv[1] if len(sys.argv) > 1 else "hist"
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0; hi = int(sys.argv[3]) if len(sys.argv) > 3 else 10**6
cnt = defaultdict(int); rows = []
for o in O:
    p = C[o["pi"]]; j = cnt[o["pi"]]; cnt[o["pi"]] += 1
    tid, s, e = p["terms"][j]
    rows.append((o, p, tid, s, e, f"{p['k']}|{p['a'] + s}|{tid}"))
if mode == "hist":
    sel = [r for r in rows if r[0]["src"] == "modelo" and r[0]["final"] in ("hist", "topo")]
else:
    sel = [r for r in rows if r[0]["src"] == "modelo" and r[0]["final"] in ("other", "regime") and (r[0]["p_hist"] > 0.15 or r[0]["zs"] > 0.5)]
print(len(sel), "occurrences")
for n, (o, p, tid, s, e, k) in enumerate(sel[lo:hi], lo):
    print(f"[{n}] {k} {o['final']} p_hist={o['p_hist']:.2f} | " + re.sub(r"\s+", " ", p["text"][max(0, s - 160):e + 160]))
