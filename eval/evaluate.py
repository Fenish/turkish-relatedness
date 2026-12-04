"""Evaluates an exported table on the hand-made gold sets (CPU only, needs numpy + this package).

  python eval/evaluate.py TABLE_DIR [--split test|dev|all] [--fixed]

  --fixed   use the audited gold (gold/pairs.fixed.tsv, gold/ranking.fixed.txt, see gold/AUDIT.md)

Split: md5 of the sorted pair < 0.30 -> dev, else test (same rule as the pipeline; TEST pairs were never trained on).
Pairs missing from both top-k lists score 0. Accuracy uses the table's own DEV threshold (meta.json threshold_score).
"""
import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from turkish_relatedness import Table  # noqa: E402

GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gold')


def split_of(a, b):
    k = '\t'.join(sorted([a, b]))
    h = int(hashlib.md5(k.encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'dev' if h < 0.30 else 'test'


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = (y == 1).sum()
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load_pairs(path):
    out = []
    for i, l in enumerate(open(path, encoding='utf-8')):
        if i == 0 or not l.strip() or l.startswith('#'):
            continue
        p = l.rstrip('\n').split('\t')
        out.append((p[0], p[1], int(p[2]), p[3] if len(p) > 3 else ''))
    return out


def load_ranking(path):
    out = []
    for l in open(path, encoding='utf-8'):
        if l.startswith('#') or ':' not in l:
            continue
        s, rest = l.rstrip('\n').split(':', 1)
        c, f = rest.split('|')
        out.append((s.strip(), c.split(), f.split()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('table')
    ap.add_argument('--split', default='test', choices=['test', 'dev', 'all'])
    ap.add_argument('--fixed', action='store_true')
    a = ap.parse_args()
    t = Table(a.table)
    sfx = '.fixed' if a.fixed else ''
    thr = float(t.meta['threshold_score'])

    rows = [r for r in load_pairs(os.path.join(GOLD, f'pairs{sfx}.tsv')) if a.split == 'all' or split_of(r[0], r[1]) == a.split]
    y, s, typ, oov = [], [], [], 0
    for x, z, label, kind in rows:
        v = t.score(x, z)
        if v is None:
            oov += 1
            continue
        y.append(label); s.append(v); typ.append(kind)
    y, s, typ = np.array(y), np.array(s), np.array(typ)
    pred = s >= thr
    look = typ == 'lookalike'
    print(f'# pairs{sfx}.tsv split={a.split}: {len(y)} pairs ({oov} with a word outside the vocabulary skipped)')
    print(f'AUC                 {auc(y, s):.4f}')
    print(f'accuracy @ {thr:.3f}   {(pred == (y == 1)).mean():.4f}')
    print(f'positive recall     {pred[y == 1].mean():.4f}')
    if look.any():
        print(f'look-alike reject   {(~pred[look]).mean():.4f}  (n={look.sum()})')

    rk = load_ranking(os.path.join(GOLD, f'ranking{sfx}.txt'))
    close, far, allin = [], [], []
    n = len(t)
    for target, cl, fa in rk:
        if target not in t:
            continue
        i = t.index[target]
        rank = {int(j): r + 1 for r, j in enumerate(t.ids[i])}
        rk = lambda w: rank.get(t.index.get(w, -1), n)  # outside the top-k: last
        c = [rk(w) for w in cl if w in t]
        f = [rk(w) for w in fa if w in t]
        if not c or not f:
            continue
        close += c; far += f
        allin.append(max(c) < min(f))
    print(f'# ranking{sfx}.txt: {len(allin)} targets (all splits; ranks beyond top-{t.ids.shape[1]} count as {n})')
    print(f'close median rank   {np.median(close):.0f}')
    print(f'far median rank     {np.median(far):.0f}')
    print(f'all close before all far  {np.mean(allin):.2f}')


if __name__ == '__main__':
    main()
