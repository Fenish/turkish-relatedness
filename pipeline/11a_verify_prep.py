"""Build the verification work list: student top-120 neighbor pairs (unique, unordered), priority = best rank.
Reuses existing teacher scores (single-order r1/disc1 labels contribute the order that was asked; eval/gold both orders).
Outputs: verify_pairs.npy [M,2] int32 (a<b), verify_known.npy [M,2] float32 (sab: vocab[a]->vocab[b], sba; nan = missing)."""
import json
import numpy as np
from common import *

N = len(load_vocab())
K = 120
vocab = load_vocab()
widx = {w: i for i, w in enumerate(vocab)}


def key(a, b):
    return min(a, b) * N + max(a, b)


r = np.load(HERE + '/rel.npz')
ids = r['ids'][:, :K].astype(np.int64)
rows = np.repeat(np.arange(N, dtype=np.int64), K)
rank = np.tile(np.arange(K), N)
kk = np.minimum(rows, ids.ravel()) * N + np.maximum(rows, ids.ravel())
order = np.lexsort((kk, rank))
kk_s, rank_s = kk[order], rank[order]
uk, first = np.unique(kk_s, return_index=True)
best = rank_s[first]
o2 = np.lexsort((uk, best))
keys = uk[o2]
print('unique pairs', len(keys))
M = len(keys)
known = np.full((M, 2), np.nan, np.float32)
pos = {int(k): i for i, k in enumerate(keys)}


def put(a, b, s_asked_a_first, asked_a_first):
    """record a score for asked order; asked_a_first: asked (vocab[a], vocab[b]) with the given a,b as stored"""
    k = key(a, b)
    i = pos.get(k)
    if i is None:
        return
    lo = min(a, b)
    ab = (asked_a_first and a == lo) or ((not asked_a_first) and b == lo)  # asked lo->hi
    known[i, 0 if ab else 1] = s_asked_a_first


def load_single(jf, pf, check=None):
    pairs = np.load(pf)
    flip = np.random.default_rng(1).random(len(pairs)) < 0.5
    out = []
    for k, l in enumerate(open(jf, encoding='utf-8')):
        d = json.loads(l)
        out.append((d['a'], d['b'], d['s'], not flip[k]))
    return out


# validation of the flip reconstruction against both-order eval labels
ev = {}
for l in open(HERE + '/teacher_eval.jsonl', encoding='utf-8'):
    d = json.loads(l)
    ev[(d['a'], d['b'])] = (d['sab'], d['sba'])
single = load_single(HERE + '/teacher_r1.jsonl', HERE + '/pairs_r1a.npy') + load_single(HERE + '/teacher_disc1.jsonl', HERE + '/pairs_disc1.npy')
err_ok, err_bad, n = 0.0, 0.0, 0
for a, b, s, af in single:
    if (a, b) in ev:
        sab, sba = ev[(a, b)]
        n += 1
        err_ok += abs(s - (sab if af else sba)); err_bad += abs(s - (sba if af else sab))
print('validation n', n, 'err(assumed order)', err_ok / max(n, 1), 'err(other order)', err_bad / max(n, 1))

for a, b, s, af in single:
    put(a, b, s, af)
for (a, b), (sab, sba) in ev.items():
    put(a, b, sab, True); put(a, b, sba, False)
tg = np.load(HERE + '/teacher_gold.npz')
allg = load_gold()
for i, (x, y, l, t) in enumerate(allg):
    if x in widx and y in widx:
        put(widx[x], widx[y], float(tg['v5_ab'][i]), True)
        put(widx[x], widx[y], float(tg['v5_ba'][i]), False)
full = (~np.isnan(known)).all(1)
half = (~np.isnan(known)).sum(1) == 1
print('both known', full.sum(), 'one known', half.sum(), 'prompts to run', int(2 * M - (~np.isnan(known)).sum()))
np.save(HERE + '/verify_pairs.npy', np.stack([keys // N, keys % N], 1).astype(np.int32))
np.save(HERE + '/verify_known.npy', known)
