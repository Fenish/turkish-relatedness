"""direct_scores.txt (+ reason_scores.txt overrides) -> rel-direct.npz in the rel table format (ids/score [N,300]).
A pair's grade is the mean of both directions (0-3); score = (grade + 0.05) / 3.1. The rest of a word's
rel-verified links follow below, squeezed under LOW so they still rank but never pass the acceptance threshold.
usage: python 15_direct_npz.py"""
import os

import numpy as np
from common import GOLD, REL, WORK  # noqa: F401

HERE = REL
LOW = 0.3
W = 300


def main():
    z = np.load(os.path.join(HERE, 'rel-verified.npz'))
    ids, sc = z['ids'], z['score']
    n = len(ids)
    grade = {}
    for name in ('direct_scores.txt', 'direct_scores_ext.txt', 'reason_scores.txt', 'reason_scores_ext.txt'):
        p = os.path.join(HERE, name)
        if not os.path.exists(p):
            continue
        for l in open(p, encoding='utf-8'):
            f = l.rstrip('\n').split('\t')
            if len(f) >= 4:
                grade[(int(f[0]), int(f[1]))] = (float(f[2]) + float(f[3])) / 2
    nb = [dict() for _ in range(n)]
    for (i, j), g in grade.items():
        s = (g + 0.05) / 3.1
        nb[i][j] = s
        nb[j][i] = s
    out_i = np.full((n, W), -1, np.int32)
    out_s = np.zeros((n, W), np.float32)
    for i in range(n):
        top = sorted(nb[i].items(), key=lambda x: -x[1])
        seen = {j for j, _ in top}
        rest = [(int(j), float(s) * LOW) for j, s in zip(ids[i], sc[i]) if j >= 0 and j != i and int(j) not in seen]
        row = sorted(top + rest, key=lambda x: -x[1])[:W]
        for r, (j, s) in enumerate(row):
            out_i[i, r], out_s[i, r] = j, s
    np.savez(os.path.join(HERE, 'rel-direct.npz'), ids=out_i, score=out_s)
    print(f"graded pairs {len(grade)}  rows with graded links {sum(1 for d in nb if d)}/{n}")


if __name__ == '__main__':
    main()
