"""Graded links -> rel-combo.npz (rel table format, ids/score [N,300]).
A pair's score is P(strong link) from a logistic model over the direct 0-3 grades (mean/min/max of both
directions) and the other sources: verified P, LLM association rank, Wikipedia PPMI rank, dictionary rank and
relation types. It is fitted on vocab2/strength.tsv (grade >= 2 strong, <= 1 weak) with the grades of
direct_en_pilot.tsv. Links without a direct grade keep their verified order squeezed under LOW, so they rank in
the ranking but never pass the acceptance threshold. Prints the threshold that lets through at most 1.5 % of grade-0 pairs.
usage: python combo.py"""
import os

import numpy as np
from common import GOLD, REL, WORK  # noqa: F401

HERE = REL
SRC = WORK
LOW = 0.3
W = 300
BITS = [1, 2, 8, 16, 32, 64, 1024, 512, 256]   # syn colloc hyper hypo mero holo gloss1 gloss2 domain


def ranks(ids, n):
    """(i, j) -> best rank of j in i's row or i in j's row."""
    out = {}
    for i in range(len(ids)):
        for r, j in enumerate(ids[i]):
            j = int(j)
            if j < 0 or j == i:
                continue
            k = (min(i, j), max(i, j))
            if r < out.get(k, n):
                out[k] = r
    return out


class Feats:
    def __init__(self):
        v = np.load(os.path.join(HERE, 'rel-verified.npz'))
        self.ver = {}
        for i, (row, sc) in enumerate(zip(v['ids'], v['score'])):
            for j, s in zip(row, sc):
                j = int(j)
                if j >= 0 and j != i:
                    k = (min(i, j), max(i, j))
                    self.ver[k] = max(self.ver.get(k, 0.0), float(s))
        self.verified = v
        self.llm = ranks(np.load(os.path.join(SRC, 'llm.npz'))['ids'], 40)
        self.wiki = ranks(np.load(os.path.join(SRC, 'wiki.npz'))['ids'], 150)
        d = np.load(os.path.join(SRC, 'dict', 'dict.npz'))
        self.dict = ranks(d['ids'], 100)
        self.mask = {}
        for i, (row, tm) in enumerate(zip(d['ids'], d['typemask'])):
            for j, m in zip(row, tm):
                j = int(j)
                if j >= 0 and j != i:
                    k = (min(i, j), max(i, j))
                    self.mask[k] = self.mask.get(k, 0) | int(m)

    def row(self, i, j, ab, ba):
        k = (min(i, j), max(i, j))
        lr, wr, dr, m = self.llm.get(k, 40), self.wiki.get(k, 150), self.dict.get(k, 100), self.mask.get(k, 0)
        base = [(ab + ba) / 2, min(ab, ba), max(ab, ba), self.ver.get(k, 0.0), np.log1p(lr), lr < 40,
                np.log1p(wr), wr < 150, np.log1p(dr), dr < 100]
        return base + [(m & b) > 0 for b in BITS]


def fit(F, y, l2=1.0, it=4000, lr=0.1):
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = (F - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= lr * float((p - y).mean())
    return lambda X: 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def main():
    words = [l.rstrip('\n') for l in open(os.path.join(HERE, 'rel-words.txt'), encoding='utf-8')]
    wi = {w: i for i, w in enumerate(words)}
    f = Feats()
    grade = {}
    for line in open(os.path.join(GOLD, 'strength.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and p[2].isdigit():
            grade[(p[0], p[1])] = int(p[2])
    X, g = [], []
    for line in open(os.path.join(HERE, 'direct_en_pilot.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if p[0] in wi and p[1] in wi and (p[0], p[1]) in grade:
            X.append(f.row(wi[p[0]], wi[p[1]], float(p[3]), float(p[4])))
            g.append(grade[(p[0], p[1])])
    X, g = np.array(X, float), np.array(g)
    model = fit(X, (g >= 2).astype(float))
    s = model(X)
    thr = float(np.sort(s[g == 0])[int(len(s[g == 0]) * 0.985)])
    print(f"train {len(g)}: threshold {thr:.3f}  strong {(s[g >= 2] > thr).mean():.2f}  "
          f"g1 {(s[g == 1] > thr).mean():.2f}  g0 {(s[g == 0] > thr).mean():.3f}")

    graded = {}
    for name in ('direct_scores.txt', 'direct_scores_ext.txt', 'reason_scores.txt', 'reason_scores_ext.txt'):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            for line in open(path, encoding='utf-8'):
                p = line.rstrip('\n').split('\t')
                if len(p) >= 4:
                    graded[(int(p[0]), int(p[1]))] = (float(p[2]), float(p[3]))
    keys = list(graded)
    P = model(np.array([f.row(i, j, *graded[(i, j)]) for i, j in keys], float)) if keys else []
    # a primary-sense dictionary synonym the teacher does not reject passes (the direct prompt underrates synonyms:
    # kelime-sözcük 0.8/1.4)
    syn = set()
    for line in open(os.path.join(SRC, 'dict', 'edges.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 4 and p[2] == 'syn' and p[0] in wi and p[1] in wi and any(':' not in t for t in p[3].split(',')):
            i, j = wi[p[0]], wi[p[1]]
            syn.add((min(i, j), max(i, j)))
    P = np.array(P, float)
    lift = 0
    for q, k in enumerate(keys):
        if k in syn and sum(graded[k]) / 2 >= 1.2 and P[q] < thr + 0.15:
            P[q] = thr + 0.15
            lift += 1
    print(f"synonyms lifted over the threshold: {lift}")
    n = len(words)
    nb = [dict() for _ in range(n)]
    for (i, j), s in zip(keys, P):
        nb[i][j] = nb[j][i] = float(s)
    v = f.verified
    out_i, out_s = np.full((n, W), -1, np.int32), np.zeros((n, W), np.float32)
    for i in range(n):
        row = dict(nb[i])
        for j, s in zip(v['ids'][i], v['score'][i]):
            j = int(j)
            if j >= 0 and j != i and j not in row:
                row[j] = float(s) * LOW
        top = sorted(row.items(), key=lambda x: -x[1])[:W]
        for r, (j, s) in enumerate(top):
            out_i[i, r], out_s[i, r] = j, s
    np.savez(os.path.join(HERE, 'rel-combo.npz'), ids=out_i, score=out_s)
    acc = (out_s >= thr).sum(1)
    print(f"graded pairs {len(keys)}  links over threshold per word: mean {acc.mean():.1f} median {np.median(acc):.0f} "
          f"none {(acc == 0).sum()}")
    with open(os.path.join(HERE, 'combo_thr.txt'), 'w') as fh:
        fh.write(f"{thr:.6f}\n")


if __name__ == '__main__':
    main()
