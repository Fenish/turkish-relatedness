"""Candidate pair generation for teacher labelling.
  python 07_pairs.py round1 [SCALE]   -> pairs_r1.npy  (int32 [n,2], a<b) + pairs_r1_src.npy (uint16 source bitmask)
Source bits: 1 qw8<=30, 2 qw8 31-300, 4 qw8 301-3000, 8 trbert, 16 ft, 32 wiki, 64 llm, 128 dict, 256 lookalike, 512 random,
             1024 student-discovery (round 2)
"""
import importlib
import json
import sys
import numpy as np
from common import *

BITS = dict(q1=1, q2=2, q3=4, trbert=8, ft=16, wiki=32, llm=64, dict=128, look=256, rand=512, disc=1024)


def tr_lower(s):
    return s.replace('İ', 'i').replace('I', 'ı').lower()


def lookalike_lists(vocab, maxper=40, seed=0):
    """per-word list of look-alike candidates: edit distance<=2 (len>=4 words) or shared prefix>=4 / (len>=5)."""
    rng = np.random.default_rng(seed)
    N = len(vocab)
    from collections import defaultdict
    dele = defaultdict(list)
    for i, w in enumerate(vocab):
        if len(w) < 4 or ' ' in w:
            continue
        vs = {w}
        for k in range(len(w)):
            vs.add(w[:k] + w[k + 1:])
        for v1 in list(vs):
            for k in range(len(v1)):
                vs.add(v1[:k] + v1[k + 1:])
        for v in vs:
            if len(v) >= 3:
                dele[v].append(i)
    cand = [set() for _ in range(N)]
    for v, lst in dele.items():
        if 1 < len(lst) <= 60:
            for i in lst:
                for j in lst:
                    if i != j:
                        cand[i].add(j)
    pref = defaultdict(list)
    for i, w in enumerate(vocab):
        if len(w) >= 5 and ' ' not in w:
            pref[w[:4]].append(i)
    for v, lst in pref.items():
        if 1 < len(lst) <= 200:
            for i in lst:
                for j in rng.choice(lst, min(len(lst), 12), replace=False):
                    if i != j:
                        cand[i].add(int(j)); cand[int(j)].add(i)
    pref3 = defaultdict(list)
    for i, w in enumerate(vocab):
        if len(w) >= 6 and ' ' not in w:
            pref3[w[:3]].append(i)
    for v, lst in pref3.items():
        if len(lst) > 1:
            for i in lst:
                for j in rng.choice(lst, min(len(lst), 5), replace=False):
                    if i != j:
                        cand[i].add(int(j)); cand[int(j)].add(i)
    return [sorted(c) for c in cand]


def round1(scale=1.0, seed=0):
    vocab = load_vocab()
    N = len(vocab)
    rng = np.random.default_rng(seed)
    nb = dict(np.load(HERE + '/nbrs.npz'))
    wiki = np.load(WORK + '/wiki.npz')['ids']
    dic = np.load(WORK + '/dict/dict.npz')['ids']
    mapper = importlib.import_module('04_llm_assoc').mapper
    m = mapper(vocab)
    widx = {w: i for i, w in enumerate(vocab)}
    llm = {}
    for l in open(WORK + '/llm-raw.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r['w'] in widx:
            row = []
            for t in r['out']:
                j = m(t)
                if j is not None and j != widx[r['w']] and j not in row:
                    row.append(j)
            llm[widx[r['w']]] = row
    look = lookalike_lists(vocab)
    print('lookalike cands/word mean', np.mean([len(x) for x in look]), flush=True)
    pairs = {}

    def add(a, b, bit):
        if a == b or a < 0 or b < 0:
            return
        k = (a, b) if a < b else (b, a)
        pairs[k] = pairs.get(k, 0) | bit

    def take(lst, n, bit, i):
        lst = [int(x) for x in lst if x >= 0 and x != i]
        n = int(round(n * scale + rng.random() - 0.5)) if scale != 1 else n
        if n <= 0 or not lst:
            return
        sel = rng.choice(len(lst), min(n, len(lst)), replace=False)
        for s in sel:
            add(i, lst[s], bit)

    for i in range(N):
        if i < len(nb['qw8_ids']):
            q = nb['qw8_ids'][i]
            take(q[:30], 8, BITS['q1'], i)
            take(q[30:300], 6, BITS['q2'], i)
            take(q[300:3000], 8, BITS['q3'], i)
            take(nb['trbert_ids'][i], 4, BITS['trbert'], i)
            take(nb['ft_ids'][i], 4, BITS['ft'], i)
        take(wiki[i][:100], 6, BITS['wiki'], i)
        if i in llm:
            take(llm[i][:20], 6, BITS['llm'], i)
            take(llm[i][20:], 2, BITS['llm'], i)
        take(dic[i], 5, BITS['dict'], i)
        take(look[i], 4, BITS['look'], i)
        take(rng.integers(0, N, 6), 3, BITS['rand'], i)
    ks = np.array(list(pairs.keys()), np.int32)
    src = np.array([pairs[tuple(k)] for k in ks], np.uint16)
    # drop gold-TEST and ranking-set pairs from the training pool (they are scored separately for evaluation)
    widx = {w: i for i, w in enumerate(vocab)}
    banned = set()
    for a, b, l, t in load_gold():
        if split_of(a, b) == 'test' and a in widx and b in widx:
            x, y = sorted((widx[a], widx[b])); banned.add((x, y))
    for s, cl, fa in load_ranking():
        for w in cl + fa:
            if s in widx and w in widx:
                x, y = sorted((widx[s], widx[w])); banned.add((x, y))
    keep = np.array([(int(a), int(b)) not in banned for a, b in ks])
    print('pairs', len(ks), 'banned in pool', (~keep).sum(), flush=True)
    ks, src = ks[keep], src[keep]
    perm = rng.permutation(len(ks))
    ks, src = ks[perm], src[perm]
    np.save(HERE + '/pairs_r1.npy', ks)
    np.save(HERE + '/pairs_r1_src.npy', src)
    for n, b in BITS.items():
        print(n, int(((src & b) > 0).sum()))


if __name__ == '__main__':
    if sys.argv[1] == 'round1':
        round1(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
