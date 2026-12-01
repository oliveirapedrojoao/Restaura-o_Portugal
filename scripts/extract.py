"""Pass 1 over the whole corpus: token counts per issue + every candidate occurrence of the
Restoration lexicon, grouped into passages with speaker attribution."""
import json, re, os, sys, bisect
from collections import Counter, defaultdict
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *

WIN = 450  # chars of context on each side of a hit cluster
docs_meta, hits_out = [], []
missing = []
tok_re = re.compile(r"[a-z]+")
for x in CAT:
    k = key(x)
    fn = f"{RAW}/{k}.txt"
    if not os.path.exists(fn):
        missing.append(k); continue
    raw = open(fn, encoding="utf-8").read()
    text = clean_text(raw)
    nt = norm(text)
    ntoks = len(tok_re.findall(nt))
    docs_meta.append(dict(k=k, leg=x["leg"], sess=x["sess"], num=x["num"], date=x["date"], pages=x["pages"],
                          url=x["url"], tokens=ntoks, chars=len(text)))
    # all matches
    ms = []
    for tid, lab, cat, rx, amb in LEX_RE:
        for m in rx.finditer(nt):
            ms.append((m.start(), m.end(), tid))
    if not ms:
        continue
    ms.sort()
    spk = speaker_index(text)
    spk_off = [s[0] for s in spk]
    # cluster matches whose windows overlap
    clusters, cur = [], [ms[0]]
    for m in ms[1:]:
        if m[0] - cur[-1][1] < WIN:
            cur.append(m)
        else:
            clusters.append(cur); cur = [m]
    clusters.append(cur)
    for c in clusters:
        a = max(0, c[0][0] - WIN); b = min(len(text), c[-1][1] + WIN)
        # snap to sentence-ish boundaries
        pa = text.rfind(". ", max(0, a - 120), a)
        a = pa + 2 if pa != -1 else a
        pb = text.find(". ", b, min(len(text), b + 160))
        b = pb + 1 if pb != -1 else b
        i = bisect.bisect_right(spk_off, c[0][0]) - 1
        speaker = spk[i][1] if i >= 0 else ""
        hits_out.append(dict(k=k, date=x["date"], leg=x["leg"], a=a, b=b, rel=round(c[0][0] / max(1, len(text)), 4),
                             terms=[(m[2], m[0] - a, m[1] - a) for m in c], speaker=speaker, text=text[a:b]))

json.dump(docs_meta, open(f"{ROOT}/meta/docs.json", "w"), ensure_ascii=False)
json.dump(hits_out, open(f"{ROOT}/meta/candidates.json", "w"), ensure_ascii=False)
print("docs", len(docs_meta), "missing", len(missing), "tokens", sum(d["tokens"] for d in docs_meta), "passages", len(hits_out))
c = Counter(t[0] for h in hits_out for t in h["terms"])
for t, n in c.most_common():
    print(f"{t:20s}{n}")
