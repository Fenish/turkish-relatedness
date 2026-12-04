"""Discovery pair generation: student top-K neighbors that NO source proposed (and that are not labelled yet).
  python 10_discover.py STUDENT_DIR OUT_PREFIX N_TARGET LABELS.jsonl[,..]
-> OUT_PREFIX.npy / OUT_PREFIX_src.npy (src bit 1024)
"""
import importlib
import json, sys
import numpy as np
import torch
from common import *

N = len(load_vocab())


def proposal_keys(vocab):
    nb = dict(np.load(HERE + '/nbrs.npz'))
    wiki = np.load(WORK + '/wiki.npz')['ids']
    dic = np.load(WORK + '/dict/dict.npz')['ids']
    mapper = importlib.import_module('04_llm_assoc').mapper
    m = mapper(vocab); widx = {w: i for i, w in enumerate(vocab)}
    rows = []
    def add(i, lst):
        lst = np.asarray(lst, np.int64); lst = lst[(lst >= 0) & (lst != i)]
        rows.append(np.minimum(lst, i) * N + np.maximum(lst, i))
    for i in range(N):
        if i < len(nb['qw8_ids']):
            add(i, nb['qw8_ids'][i][:300]); add(i, nb['trbert_ids'][i]); add(i, nb['ft_ids'][i])
        add(i, wiki[i]); add(i, dic[i])
    for l in open(WORK + '/llm-raw.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r['w'] in widx:
            add(widx[r['w']], [j for j in (m(t) for t in r['out']) if j is not None])
    return np.unique(np.concatenate(rows))


def hit(arr, keys):
    p = np.searchsorted(arr, keys)
    p[p >= len(arr)] = len(arr) - 1
    return arr[p] == keys


def main():
    sdir, outp, target, labs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
    vocab = load_vocab()
    emb = torch.tensor(np.load(sdir + '/emb.npy')).cuda()
    rng = np.random.default_rng(5)
    prop = proposal_keys(vocab)
    lab = []
    for f in labs:
        for l in open(f, encoding='utf-8'):
            r = json.loads(l); a, b = r['a'], r['b']; lab.append(min(a, b) * N + max(a, b))
    lab = np.unique(np.array(lab, np.int64))
    ban = np.array([a * N + b for a, b in banned_pairs(vocab)], np.int64)
    skip = np.unique(np.concatenate([lab, ban]))
    print('proposal keys', len(prop), 'labelled', len(lab), flush=True)
    A, B = [], []
    for s in range(0, N, 1024):
        S = emb[s:s + 1024] @ emb.T
        r = torch.arange(S.shape[0], device=S.device)
        S[r, r + s] = -9
        v, p = S.float().topk(300, dim=1)
        p = p.cpu().numpy()
        for k in range(p.shape[0]):
            i = s + k
            keys = np.minimum(p[k], i) * N + np.maximum(p[k], i)
            ok = ~hit(prop, keys) & ~hit(skip, keys)
            idx = np.where(ok)[0]
            top, rest = idx[idx < 100], idx[idx >= 100]
            sel = list(rng.choice(top, min(6, len(top)), replace=False)) + list(rng.choice(rest, min(3, len(rest)), replace=False))
            for j in sel:
                A.append(i); B.append(int(p[k][j]))
    P = np.array([(min(a, b), max(a, b)) for a, b in zip(A, B)], np.int32)
    P = np.unique(P, axis=0)
    P = P[rng.permutation(len(P))][:target]
    np.save(outp + '.npy', P); np.save(outp + '_src.npy', np.full(len(P), 1024, np.uint16))
    print('discovery pairs', len(P), flush=True)


if __name__ == '__main__':
    main()
