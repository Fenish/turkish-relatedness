"""python 12a_platt.py data/work/rel/student  -> platt.json in dir, rel.npz, rel-words.txt (top-300, calibrated P(related))"""
import json, sys
import numpy as np, torch
from common import *
from eval_sources import platt_fit, gold_arrays, vocab, N

sdir = sys.argv[1]
emb = np.load(sdir + '/emb.npy').astype(np.float32)
a, b, y, t, sp, g = gold_arrays()
dev = sp == 'dev'
cos = (emb[a] * emb[b]).sum(1)
A, B = platt_fit(cos[dev], y[dev])
json.dump({'a': A, 'b': B}, open(sdir + '/platt.json', 'w'))
print('platt', A, B, 'dev auc', auc(y[dev], cos[dev]))
E = torch.tensor(emb).cuda()
ids = np.zeros((N, 300), np.int32); sc = np.zeros((N, 300), np.float32)
for s in range(0, N, 2048):
    S = E[s:s + 2048] @ E.T
    r = torch.arange(S.shape[0], device=S.device); S[r, r + s] = -9
    v, p = S.topk(300, dim=1)
    ids[s:s + 2048] = p.cpu().numpy(); sc[s:s + 2048] = torch.sigmoid(A * v + B).cpu().numpy()
np.savez(HERE + '/rel.npz', ids=ids, score=sc)
open(HERE + '/rel-words.txt', 'w', encoding='utf-8').write('\n'.join(vocab) + '\n')
print('rel.npz', ids.shape, 'mean top1 P', sc[:, 0].mean(), 'P@300', sc[:, -1].mean())
