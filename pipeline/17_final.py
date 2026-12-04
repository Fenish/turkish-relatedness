"""Final link table -> rel-final.npz (rel table format, ids/score [N,300]) + final_thr.txt.
Two logistic models of P(strong link) fitted on vocab2/strength.tsv (grade >= 2 strong, <= 1 weak):
  A: pairs the teacher graded 0-3 (direct_scores*.txt, reason_scores*.txt): grades + every other source
  B: every other candidate pair: the sources without a teacher grade (verified P, LLM / Wikipedia / dictionary ranks
     and relation types, Zemberek-lemma fastText cosine)
Each model gets its own threshold (at most 1.5 % of grade-0 pairs for A, 1 % for B, cross-validated) and B's scores
are mapped onto A's scale around the thresholds, so one threshold (final_thr.txt) decides for both. Words a teacher
grade put under 0.8 (look-alikes, idiom pairs) never pass through B. Cross-validated numbers go to final.md.
usage: python 17_final.py"""
import os

import numpy as np

import combo as RC
from common import GOLD, REL, WORK  # noqa: F401

HERE = RC.HERE
SRC = RC.SRC
W = 300
FT_K = 60


def main():
    words = [l.rstrip('\n') for l in open(os.path.join(HERE, 'rel-words.txt'), encoding='utf-8')]
    wi = {w: i for i, w in enumerate(words)}
    n = len(words)
    f = RC.Feats()
    ft = np.load(os.path.join(SRC, 'ft-lemma', 'mat.npy')).astype(np.float32)
    has = ft.any(1)

    def cos(i, j):
        return float(ft[i] @ ft[j]) if has[i] and has[j] else 0.0

    def rowB(i, j):
        k = (min(i, j), max(i, j))
        lr, wr, dr, m = f.llm.get(k, 40), f.wiki.get(k, 150), f.dict.get(k, 100), f.mask.get(k, 0)
        c = cos(i, j)
        return [f.ver.get(k, 0.0), np.log1p(lr), lr < 40, np.log1p(wr), wr < 150, np.log1p(dr), dr < 100,
                c, c * c, has[i] and has[j]] + [(m & b) > 0 for b in RC.BITS]

    def rowA(i, j, ab, ba):
        return f.row(i, j, ab, ba) + rowB(i, j)[7:10]

    grade = {}
    for line in open(os.path.join(GOLD, 'strength.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and p[2].isdigit():
            grade[(p[0], p[1])] = int(p[2])
    XA, XB, g = [], [], []
    for line in open(os.path.join(HERE, 'direct_en_pilot.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if p[0] in wi and p[1] in wi and (p[0], p[1]) in grade:
            i, j = wi[p[0]], wi[p[1]]
            XA.append(rowA(i, j, float(p[3]), float(p[4])))
            XB.append(rowB(i, j))
            g.append(grade[(p[0], p[1])])
    XA, XB, g = np.array(XA, float), np.array(XB, float), np.array(g)
    y = (g >= 2).astype(float)

    def thr_at(s, leak):
        return float(np.sort(s[g == 0])[min(len(s[g == 0]) - 1, int(len(s[g == 0]) * (1 - leak)))])

    rep = ['# rel-final: cross-validated on vocab2/strength.tsv (5 folds)\n',
           '| model | thr | g3 pass | g2 pass | g1 pass | g0 pass |', '|---|---|---|---|---|---|']
    fold = np.random.default_rng(0).integers(0, 5, len(y))
    thr = {}
    for name, X, leak in (('A', XA, 0.015), ('B', XB, 0.01)):
        cv = np.zeros(len(y))
        for k in range(5):
            cv[fold == k] = RC.fit(X[fold != k], y[fold != k])(X[fold == k])
        t = thr_at(cv, leak)
        rep.append(f"| {name} | {t:.3f} | " + ' | '.join(f"{(cv[g == q] > t).mean():.2f}" for q in (3, 2, 1, 0)) + ' |')
        thr[name] = t
    mA, mB = RC.fit(XA, y), RC.fit(XB, y)
    tA, tB = thr['A'], thr['B']

    def toA(s):
        s = np.asarray(s, float)
        return np.where(s >= tB, tA + (s - tB) * (1 - tA) / max(1 - tB, 1e-6), s * tA / max(tB, 1e-6) * 0.95)

    graded = {}
    for name in ('direct_scores.txt', 'direct_scores_ext.txt', 'reason_scores.txt', 'reason_scores_ext.txt'):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            for line in open(path, encoding='utf-8'):
                p = line.rstrip('\n').split('\t')
                if len(p) >= 4:
                    graded[(int(p[0]), int(p[1]))] = (float(p[2]), float(p[3]))
    keys = list(graded)
    score = {}
    for s in range(0, len(keys), 200000):
        part = keys[s:s + 200000]
        P = mA(np.array([rowA(i, j, *graded[k]) for k in part for i, j in [k]], float))
        score.update(zip(part, P.tolist()))
    syn = set()
    for line in open(os.path.join(SRC, 'dict', 'edges.tsv'), encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 4 and p[2] == 'syn' and p[0] in wi and p[1] in wi and any(':' not in t for t in p[3].split(',')):
            i, j = wi[p[0]], wi[p[1]]
            syn.add((min(i, j), max(i, j)))
    lift = 0
    for k in keys:
        if k in syn and sum(graded[k]) / 2 >= 1.2 and score[k] < tA + 0.1:
            score[k] = tA + 0.1
            lift += 1
    low = {k for k in keys if sum(graded[k]) / 2 < 0.8}

    cand = set()
    for src in (f.ver, f.llm, f.wiki, f.dict):
        cand.update(src)
    for s in range(0, n, 2000):
        S = ft[s:s + 2000] @ ft.T
        top = np.argpartition(-S, FT_K, axis=1)[:, :FT_K + 1]
        for r, row in enumerate(top):
            i = s + r
            if has[i]:
                for j in row:
                    j = int(j)
                    if j != i and has[j]:
                        cand.add((min(i, j), max(i, j)))
    cand = [k for k in cand if k not in graded and k[0] != k[1]]
    nb_pass = 0
    for s in range(0, len(cand), 300000):
        part = cand[s:s + 300000]
        P = toA(mB(np.array([rowB(i, j) for i, j in part], float)))
        for k, p in zip(part, P.tolist()):
            score[k] = p
            nb_pass += p >= tA
    for k in low:
        score[k] = min(score[k], tA * 0.9) if k not in syn else score[k]

    nb = [dict() for _ in range(n)]
    for (i, j), s in score.items():
        nb[i][j] = nb[j][i] = s
    out_i, out_s = np.full((n, W), -1, np.int32), np.zeros((n, W), np.float32)
    for i in range(n):
        top = sorted(nb[i].items(), key=lambda x: -x[1])[:W]
        for r, (j, s) in enumerate(top):
            out_i[i, r], out_s[i, r] = j, s
    np.savez(os.path.join(HERE, 'rel-final.npz'), ids=out_i, score=out_s)
    acc = (out_s >= tA).sum(1)
    rep += ['', f"teacher-graded pairs {len(keys)}, synonyms lifted {lift}, ungraded candidates {len(cand)} "
            f"(passing {nb_pass})", f"links over the threshold per word: mean {acc.mean():.1f}, median "
            f"{np.median(acc):.0f}, none {(acc == 0).sum()}"]
    open(os.path.join(HERE, 'final.md'), 'w').write('\n'.join(rep) + '\n')
    open(os.path.join(HERE, 'final_thr.txt'), 'w').write(f"{tA:.6f}\n")
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
