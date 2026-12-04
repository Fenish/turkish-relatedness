# Calibrated link strength for the relatedness model table (rel.npz: ids/score [words, 300], score = P(related)): a
# monotonic piecewise-linear map from the model's score (in logit space) to the shown percentage, fitted on the
# hand-graded pairs of eval/gold/strength.tsv (grade 3 very strong ~95 %, 2 clear ~78 %, 1 loose ~52 %, 0 below the
# acceptance threshold). The threshold itself is the score that best separates gold/pairs.tsv DEV (common.split_of),
# so a new table (rel-verified.npz) only needs this run again.
# usage: python 12b_calibrate.py [rel.npz] [thrScore]   (default data/work/rel/rel.npz; writes calib.json + calib.md next to it;
# thrScore = the table's own DEV threshold, e.g. 0.588 for rel.npz; without it the threshold is fitted on DEV here)
import json, os, sys
import numpy as np

import common as rc

THR_PCT = 40
GRADE_PCT = {1: 52, 2: 78, 3: 95}
BANDS = {3: (90, 99), 2: (70, 85), 1: (45, 60)}
EXAMPLES = [('çay', 'fincan'), ('hayvan', 'avlanmak'), ('hayvan', 'veteriner'), ('bozuk', 'para'), ('çivi', 'ceviz'),
            ('para', 'beş'), ('kayak', 'kazak'), ('kedi', 'yayınevi'), ('belgesel', 'hayvan')]
EPS = 1e-4


def logit(s):
    s = np.clip(np.asarray(s, dtype=np.float64), EPS, 1 - EPS)
    return np.log(s / (1 - s))


class Calib:
    def __init__(self, knots):
        self.x = np.array([logit(s) for s, _ in knots])
        self.y = np.array([p for _, p in knots], dtype=np.float64)

    # score -> percent (0..99); NaN (not in the table) -> 0
    def pct(self, s):
        s = np.asarray(s, dtype=np.float64)
        out = np.interp(logit(np.nan_to_num(s, nan=0.0)), self.x, self.y, left=self.y[0], right=self.y[-1])
        return np.where(np.isnan(s), 0, np.clip(np.round(out), 0, 99)).astype(np.int64)


def load(path):
    return Calib(json.load(open(path, encoding='utf8'))['knots'])


class Table:
    def __init__(self, npz, words_file=None):
        z = np.load(npz)
        self.ids, self.score = z['ids'], z['score']
        d = os.path.dirname(os.path.abspath(npz))
        words_file = words_file or next(f for f in (os.path.join(d, 'rel-words.txt'), os.path.join(rc.WORK, 'wiki-words.txt')) if os.path.exists(f))
        self.words = open(words_file, encoding='utf8').read().split('\n')
        if self.words and self.words[-1] == '': self.words.pop()
        assert len(self.words) == len(self.ids), f'{words_file}: {len(self.words)} words, table {len(self.ids)} rows'
        self.at = {w: i for i, w in enumerate(self.words)}

    # the pair's score in either row (the higher), NaN when neither row holds the other word
    def pair(self, a, b):
        i, j = self.at.get(a), self.at.get(b)
        if i is None or j is None: return None
        best = np.nan
        for x, y in ((i, j), (j, i)):
            m = np.flatnonzero(self.ids[x] == y)
            if len(m): best = np.nanmax([best, float(self.score[x, m[0]])])
        return best


def fit(table, thr=None):
    rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(rc.GOLD, 'strength.tsv'), encoding='utf8') if l.strip() and not l.startswith('#')]
    graded = [(r[0], r[1], int(r[2]), r[4] if len(r) > 4 else '', table.pair(r[0], r[1])) for r in rows]
    graded = [g for g in graded if g[4] is not None]
    # threshold: best accuracy on gold DEV (not in the table = score 0)
    dev = [(l, table.pair(a, b)) for a, b, l, t in rc.load_gold() if rc.split_of(a, b) == 'dev']
    dev = [(l, 0.0 if np.isnan(s) else s) for l, s in dev if s is not None]
    y, s = np.array([l for l, _ in dev]), np.array([s for _, s in dev])
    thr, acc = rc.best_thr(y, s) if thr is None else (thr, float(((s >= thr) == (y == 1)).mean()))
    knots = [(float(table.score[table.score > 0].min()), 1), (thr, THR_PCT)]
    # each grade's median pair (a pair missing from the table counts as the weakest) lands on the grade's percent
    for g in (1, 2, 3):
        s = np.sort(np.array([-1.0 if np.isnan(x[4]) else x[4] for x in graded if x[2] == g]))
        knots.append((float(s[len(s) // 2]), GRADE_PCT[g]))
    knots.append((1 - EPS, 99))
    # strictly increasing in both score and percent (a grade median below the threshold is pushed just above it)
    fixed = [knots[0]]
    for s, p in knots[1:]:
        ps, pp = fixed[-1]
        fixed.append((max(s, float(1 / (1 + np.exp(-(logit(ps) + 0.05))))), max(p, pp + 1)))
    return fixed, thr, acc, graded


def report(cal, thr, acc, graded, table, npz):
    pct = lambda s: int(cal.pct([s])[0])
    L = [f'# Calibration: model score -> displayed percent\n', f'Table: `{npz}`  ', f'Acceptance threshold (DEV): score {thr:.3f} → **%{THR_PCT}** (DEV acc {acc:.3f})\n',
         '## Knots (linear in logit space)\n', '| score | % |', '|---|---|']
    L += [f'| {1 / (1 + np.exp(-x)):.4f} | {int(y)} |' for x, y in zip(cal.x, cal.y)]
    L += ['', '## Grade distributions (strength.tsv)\n',
          '| grade | n | not in table | score p25/p50/p75 (in table) | % p25/p50/p75 (all) | target band | in band | >= threshold |', '|---|---|---|---|---|---|---|---|']
    for g in (3, 2, 1, 0):
        s = np.array([x[4] for x in graded if x[2] == g])
        p = cal.pct(s)
        ins = s[~np.isnan(s)]
        q = np.percentile(ins, [25, 50, 75]) if len(ins) else [np.nan] * 3
        band = BANDS.get(g, (0, THR_PCT - 1))
        L.append(f'| {g} | {len(s)} | {int(np.isnan(s).sum())} | {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} | '
                 f'{" / ".join(str(int(v)) for v in np.percentile(p, [25, 50, 75]))} | {band[0]}–{band[1]} | '
                 f'{(((p >= band[0]) & (p <= band[1])).mean() * 100):.0f}% | {((p >= THR_PCT).mean() * 100):.0f}% |')
    types = sorted(set(x[3] for x in graded if x[2] == 0 and x[3]))
    for t in types:
        p = cal.pct(np.array([x[4] for x in graded if x[2] == 0 and x[3] == t]))
        L.append(f'\nGrade 0 / {t}: n={len(p)}, below threshold {((p < THR_PCT).mean() * 100):.0f}%')
    L += ['', '## Example pairs\n', '| pair | grade | score | % | accepted |', '|---|---|---|---|---|']
    grade = {(a, b): g for a, b, g, _, _ in graded}
    for a, b in EXAMPLES:
        s = table.pair(a, b)
        g = grade.get((a, b), grade.get((b, a), '-'))
        if s is None: L.append(f'| {a}–{b} | {g} | not in vocabulary | - | - |'); continue
        p = 0 if np.isnan(s) else pct(s)
        L.append(f'| {a}–{b} | {g} | {"not in table" if np.isnan(s) else f"{s:.4f}"} | {p} | {"yes" if p >= THR_PCT else "no"} |')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    npz = sys.argv[1] if len(sys.argv) > 1 else os.path.join(rc.REL, 'rel.npz')
    out = os.path.dirname(os.path.abspath(npz))
    table = Table(npz)
    knots, thr, acc, graded = fit(table, float(sys.argv[2]) if len(sys.argv) > 2 else None)
    json.dump({'npz': os.path.basename(npz), 'threshold': THR_PCT, 'thr_score': thr, 'grade2': GRADE_PCT[2] - 8,
               'knots': [[float(s), int(p)] for s, p in knots]}, open(os.path.join(out, 'calib.json'), 'w'), indent=1)
    md = report(Calib(knots), thr, acc, graded, table, npz)
    open(os.path.join(out, 'calib.md'), 'w', encoding='utf8').write(md)
    print(md)
