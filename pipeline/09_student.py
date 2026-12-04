"""Light student: bi-encoder MLP tower over frozen qw8+trbert+ft word features (+ learned word-id embedding optional).
  python 09_student.py train OUTDIR LABELS[,..] [epochs=12] [holdout=1] [dim=512] [idemb=0]
-> OUTDIR/emb.npy (unit rows, float16), head.json
"""
import json, os, sys, time, math
import numpy as np
import torch
import torch.nn.functional as F
from common import *

N = len(load_vocab())


def features(gloss=0):
    parts = []
    for n in ('qw8', 'trbert', 'ft'):
        E = load_emb(n)
        pad = np.zeros((N - len(E), E.shape[1]), np.float32)
        parts.append(np.concatenate([E, pad]))
    if gloss:
        for n, d in (('qw8', 4096), ('trbert', 768)):
            parts.append(np.fromfile(HERE + f'/gloss_{n}.f32', dtype=np.float32).reshape(N, d))
    X = np.concatenate(parts, 1)
    has = np.zeros((N, 1), np.float32); has[:n_embedded()] = 1
    return torch.tensor(np.concatenate([X, has], 1))


class Tower(torch.nn.Module):
    def __init__(self, din, dim=512, idemb=0, hidden=2048):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(din, hidden), torch.nn.GELU(),
                                       torch.nn.Linear(hidden, dim))
        self.skip = torch.nn.Linear(din, dim, bias=False)
        self.idemb = torch.nn.Embedding(N, dim) if idemb else None
        if idemb:
            torch.nn.init.normal_(self.idemb.weight, std=0.01)
        self.logscale = torch.nn.Parameter(torch.tensor(math.log(15.0)))
        self.bias = torch.nn.Parameter(torch.tensor(-8.0))

    def forward(self, x, ids=None):
        h = self.net(x) + self.skip(x)
        if self.idemb is not None and ids is not None:
            h = h + self.idemb(ids)
        return F.normalize(h, dim=-1)

    def logit(self, c):
        return self.logscale.exp() * c + self.bias


def train(outdir, files, epochs=12, holdout=1, dim=512, idemb=0, bs=2048, lr=1e-3, gloss=0):
    os.makedirs(outdir, exist_ok=True)
    vocab = load_vocab(); widx = {w: i for i, w in enumerate(vocab)}
    X = features(gloss).cuda()
    lab = {}
    for f in files:
        for l in open(f, encoding='utf-8'):
            r = json.loads(l); lab[(min(r['a'], r['b']), max(r['a'], r['b']))] = r['s']
    A, B, S = [k[0] for k in lab], [k[1] for k in lab], list(lab.values())
    A, B, S = np.array(A), np.array(B), np.array(S, np.float32)
    ho = np.array([is_heldout_word(w) for w in vocab])
    ban = banned_pairs(vocab)
    ok = np.array([(min(a, b), max(a, b)) not in ban for a, b in zip(A, B)])
    seen = ~(ho[A] | ho[B]) if holdout else np.ones(len(A), bool)
    tri, evi = np.where(ok & seen)[0], np.where(ok & ~seen)[0]
    print(f'train={len(tri)} heldout-eval={len(evi)}', flush=True)
    m = Tower(X.shape[1], dim, idemb).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * (len(tri) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.02, 0.5 * (1 + math.cos(math.pi * s / total))))
    At, Bt, St = torch.tensor(A).cuda(), torch.tensor(B).cuda(), torch.tensor(S).cuda()
    rng = np.random.default_rng(0)
    allids = torch.arange(N).cuda()
    for ep in range(epochs):
        m.train(); perm = rng.permutation(tri)
        for s in range(0, len(perm) - bs + 1, bs):
            idx = torch.tensor(perm[s:s + bs]).cuda()
            a, b, t = At[idx], Bt[idx], St[idx]
            ea, eb = m(X[a], a), m(X[b], b)
            c = (ea * eb).sum(-1)
            c2 = (ea * eb.roll(7, 0)).sum(-1)
            loss = F.binary_cross_entropy_with_logits(m.logit(c), t) + 0.3 * F.binary_cross_entropy_with_logits(m.logit(c2), torch.zeros_like(t))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            emb = torch.cat([m(X[i:i + 4096], allids[i:i + 4096]) for i in range(0, N, 4096)])
            g = [x for x in load_gold() if split_of(x[0], x[1]) == 'dev']
            ia = torch.tensor([widx[x[0]] for x in g]).cuda(); ib = torch.tensor([widx[x[1]] for x in g]).cuda()
            da = auc(np.array([x[2] for x in g]), (emb[ia] * emb[ib]).sum(-1).cpu().numpy())
            ia, ib = torch.tensor(A[evi]).cuda(), torch.tensor(B[evi]).cuda()
            p = torch.sigmoid(m.logit((emb[ia] * emb[ib]).sum(-1))).cpu().numpy()
            tt = S[evi]
        print(f'ep{ep} loss {loss.item():.4f} DEV-gold auc {da:.4f} | heldout-word pairs corr {np.corrcoef(p, tt)[0,1]:.4f} '
              f'auc(teacher>.5) {auc((tt > 0.5).astype(int), p):.4f}', flush=True)
    np.save(outdir + '/emb.npy', emb.half().cpu().numpy())
    json.dump({'logscale': m.logscale.item(), 'bias': m.bias.item(), 'type': 'mlp'}, open(outdir + '/head.json', 'w'))
    torch.save(m.state_dict(), outdir + '/model.pt')


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[4:])
    train(sys.argv[2], sys.argv[3].split(','), epochs=int(kw.get('epochs', 12)), holdout=int(kw.get('holdout', 1)),
          dim=int(kw.get('dim', 512)), idemb=int(kw.get('idemb', 0)), gloss=int(kw.get('gloss', 0)))
