"""Top-K neighbors of every embedding source -> nbrs.npz (ids into the vocab; extras have no embedding)"""
import numpy as np
import torch
from common import *

N = len(load_vocab())
out = {}
for name, K in (('qw8', 3000), ('trbert', 300), ('ft', 300)):
    E = load_emb(name)
    E = torch.nn.functional.normalize(torch.from_numpy(E).cuda().half(), dim=1)
    n = len(E)
    ids = np.zeros((n, K), np.uint16)
    sc = np.zeros((n, K), np.float16)
    for s in range(0, n, 512):
        S = (E[s:s + 512] @ E.T).float()
        r = torch.arange(S.shape[0], device=S.device)
        S[r, r + s] = -9
        v, p = S.topk(K, dim=1)
        ids[s:s + 512] = p.cpu().numpy().astype(np.uint16)
        sc[s:s + 512] = v.cpu().numpy().astype(np.float16)
    out[name + '_ids'] = ids
    out[name + '_sc'] = sc
    print(name, ids.shape, flush=True)
np.savez(HERE + '/nbrs.npz', **out)
