"""Diachronic word embeddings (word2vec) over the full corpus: one model per period, aligned with
orthogonal Procrustes, plus a full-corpus model used for lexicon expansion."""
import json, re, sys, os
import numpy as np
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *

PERIODS = {"1935–1945": (1, 3), "1945–1961": (4, 7), "1961–1974": (8, 11)}
tok = re.compile(r"[a-z]+|1[0-9]{3}")
STOP = set()
sents = {p: [] for p in PERIODS}
for x in CAT:
    fn = f"{RAW}/{key(x)}.txt"
    if not os.path.exists(fn): continue
    nt = norm(clean_text(open(fn, encoding="utf-8").read()))
    nt = re.sub(r"\bd\.\s?joao\s+(?:iv|lv|1v)\b", " djoao_iv ", nt)
    nt = re.sub(r"\b1\s?\.?\s?o\s+de\s+dezembro\b", " primeiro_dezembro ", nt)
    nt = re.sub(r"\bvila\s+vicosa\b", " vila_vicosa ", nt); nt = re.sub(r"\bmontes\s+claros\b", " montes_claros ", nt); nt = re.sub(r"\balcacer[\s-]+quibir\b", " alcacer_quibir ", nt)
    p = next(p for p, (a, b) in PERIODS.items() if a <= x["leg"] <= b)
    for s in re.split(r"[.;:!?]\s+|\n+", nt):
        w = [t for t in re.findall(r"[a-z_]+|1[0-9]{3}", s) if len(t) > 1 or t in ("a", "o", "e")]
        if len(w) > 3: sents[p].append(w)

allsents = [s for p in PERIODS for s in sents[p]]
print("sentences", {p: len(v) for p, v in sents.items()}, flush=True)
os.makedirs(f"{ROOT}/w2v", exist_ok=True)
full = Word2Vec(allsents, vector_size=150, window=5, min_count=8, workers=2, epochs=5, sg=1, negative=5, sample=1e-4, seed=7)
full.save(f"{ROOT}/w2v/full.model"); print("full vocab", len(full.wv), flush=True)
models = {}
for p, ss in sents.items():
    m = Word2Vec(ss, vector_size=150, window=5, min_count=5, workers=2, epochs=6, sg=1, negative=5, sample=1e-4, seed=7)
    m.save(f"{ROOT}/w2v/{p}.model"); models[p] = m; print(p, "vocab", len(m.wv), flush=True)
