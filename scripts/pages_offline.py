"""Printed page of each passage from the running heads left in the OCR text (no network)."""
import json, re, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
P = json.load(open(f"{ROOT}/meta/passages.json"))
EVEN = re.compile(r"(?<![\d.])(\d{1,4})\s+DI[AÁ]RIO\s+DAS\s+SESS[OÕ]ES\s*[—–-]?\s*N\.?\s*[º°o.]*\s*\d+")
ODD = re.compile(r"\b\d{1,2}\s+DE\s+(?:JANEIRO|FEVEREIRO|MARÇO|MARCO|ABRIL|MAIO|JUNHO|JULHO|AGOSTO|SETEMBRO|OUTUBRO|NOVEMBRO|DEZEMBRO)\s+DE\s+19\d\d\s+(\d{1,4})(?!\d)")
cache = {}
out = {}; stats = {"ok": 0, "none": 0}
for i, p in enumerate(P):
    if p["k"] not in cache:
        t = clean_text(open(f"{RAW}/{p['k']}.txt", encoding="utf-8").read())
        hs = sorted([(m.start(), int(m.group(1))) for m in EVEN.finditer(t)] + [(m.start(), int(m.group(1))) for m in ODD.finditer(t)])
        # keep a consistent increasing sequence
        seq = []
        for o, n in hs:
            if not seq or (0 < n - seq[-1][1] <= 3):
                seq.append((o, n))
            elif seq and n <= seq[-1][1]:
                continue
        cache[p["k"]] = seq
    seq = cache[p["k"]]
    off = p["a"] + p["terms"][0]["s"]
    if len(seq) >= 2:
        before = [n for o, n in seq if o <= off]
        pg = before[-1] if before else seq[0][1] - 1
        out[str(i)] = dict(page=pg, ok=True); stats["ok"] += 1
    else:
        out[str(i)] = dict(page=None, ok=False); stats["none"] += 1
json.dump(out, open(f"{ROOT}/meta/pages.json", "w"))
print(stats)
