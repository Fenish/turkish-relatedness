"""Evaluation -> eval.md.  python eval_sources.py STUDENT_DIR [HELDOUT_STUDENT_DIR]
TEST numbers are produced here only (threshold chosen on DEV)."""
import importlib
import json, os, sys
import numpy as np
from common import *

N = len(load_vocab())
NE = n_embedded()
vocab = load_vocab()
widx = {w: i for i, w in enumerate(vocab)}


def tr_lower(s):
    return s.replace('İ', 'i').replace('I', 'ı').lower()


class Sources:
    def __init__(self):
        self.emb = {}
        for n in ('qw8', 'trbert', 'ft'):
            E = load_emb(n)
            E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
            self.emb[n] = E
        self.wiki = np.load(WORK + '/wiki.npz')
        d = np.load(WORK + '/dict/dict.npz')
        self.dict_ids, self.dict_sc = d['ids'], d['score']
        self.wiki_ids, self.wiki_sc = self.wiki['ids'], self.wiki['score']
        mapper = importlib.import_module('04_llm_assoc').mapper
        m = mapper(vocab)
        self.llm = {}
        for l in open(WORK + '/llm-raw.jsonl', encoding='utf-8'):
            r = json.loads(l)
            if r['w'] in widx:
                row = []
                for t in r['out']:
                    j = m(t)
                    if j is not None and j != widx[r['w']] and j not in row:
                        row.append(j)
                self.llm[widx[r['w']]] = row

    @staticmethod
    def _lookup(ids, sc, a, b):
        out = np.zeros(len(a), np.float32)
        for k, (x, y) in enumerate(zip(a, b)):
            for p, q in ((x, y), (y, x)):
                w = np.where(ids[p] == q)[0]
                if len(w):
                    out[k] = max(out[k], sc[p][w[0]])
        return out

    def score(self, name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        if name in self.emb:
            E = self.emb[name]
            ok = (a < len(E)) & (b < len(E))
            out = np.full(len(a), -1.0, np.float32)
            out[ok] = (E[a[ok]] * E[b[ok]]).sum(1)
            return out
        if name == 'wiki':
            return self._lookup(self.wiki_ids, self.wiki_sc, a, b)
        if name == 'dict':
            return self._lookup(self.dict_ids, np.maximum(self.dict_sc, 1e-3), a, b)
        if name == 'llm':
            out = np.zeros(len(a), np.float32)
            for k, (x, y) in enumerate(zip(a, b)):
                for p, q in ((x, y), (y, x)):
                    r = self.llm.get(p, [])
                    if q in r:
                        out[k] = max(out[k], 1.0 / (1.0 + 0.1 * r.index(q)))
            return out
        raise KeyError(name)


def gold_arrays():
    g = [x for x in load_gold() if x[0] in widx and x[1] in widx]
    a = np.array([widx[x[0]] for x in g]); b = np.array([widx[x[1]] for x in g])
    y = np.array([x[2] for x in g]); t = np.array([x[3] for x in g])
    sp = np.array([split_of(x[0], x[1]) for x in g])
    return a, b, y, t, sp, g


def report_row(name, s, y, t, sp):
    dev, test = sp == 'dev', sp == 'test'
    thr, dacc = best_thr(y[dev], s[dev])
    pred = s >= thr
    acc = (pred[test] == (y[test] == 1)).mean()
    la = test & (t == 'lookalike')
    rej = (~pred[la]).mean()
    rec = pred[test & (y == 1)].mean()
    return dict(name=name, auc=auc(y[test], s[test]), dev_auc=auc(y[dev], s[dev]), thr=thr, acc=acc, dev_acc=dacc,
                look_rej=rej, pos_rec=rec, auc_look=auc(y[test & ((y == 1) | (t == 'lookalike'))],
                                                         s[test & ((y == 1) | (t == 'lookalike'))]))


def ranking_eval(score_row_fn, name):
    """score_row_fn(i) -> scores of all N words vs word i. mean rank (1=best) of close vs far words."""
    cr, fr, aucs, perfect, n = [], [], [], 0, 0
    for s, cl, fa in load_ranking():
        if s not in widx or widx[s] >= NE:
            continue
        sc = score_row_fn(widx[s]).astype(np.float64).copy()
        sc[widx[s]] = -1e9
        order = np.argsort(-sc)
        rank = np.empty(N, np.int64); rank[order] = np.arange(1, N + 1)
        c = [rank[widx[w]] for w in cl if w in widx and widx[w] < NE]; f = [rank[widx[w]] for w in fa if w in widx and widx[w] < NE]
        if not c or not f:
            continue
        cr += c; fr += f; n += 1
        aucs.append(np.mean([[ci < fi for fi in f] for ci in c]))
        perfect += max(c) < min(f)
    return dict(name=name, close_mean_rank=np.mean(cr), close_median=np.median(cr), far_mean_rank=np.mean(fr),
                far_median=np.median(fr), pair_acc=np.mean(aucs), all_close_before_far=perfect / n, n=n)


def platt_fit(x, y, it=2000):
    a, b = 10.0, -5.0
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(a * x + b)))
        g = p - y
        H = np.array([[np.sum(p * (1 - p) * x * x), np.sum(p * (1 - p) * x)], [np.sum(p * (1 - p) * x), np.sum(p * (1 - p))]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(H, np.array([np.sum(g * x), np.sum(g)]))
        a, b = a - d[0], b - d[1]
        if np.abs(d).max() < 1e-8:
            break
    return float(a), float(b)


CHECK_REL = [('hayvan', 'veteriner'), ('hayvan', 'avlanmak'), ('belgesel', 'hayvan'), ('kalp', 'doktor'), ('plaj', 'şort'),
             ('ağaç', 'su'), ('köpek', 'kemik'), ('güneş', 'yaz'), ('kayak', 'kar'), ('bozuk', 'para')]
CHECK_UNREL = [('çivi', 'ceviz'), ('kayak', 'kazak'), ('kedi', 'yayınevi'), ('labrador', 'laboratuvar')]


def load_teacher_eval():
    d = {}
    p = HERE + '/teacher_eval.jsonl'
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            r = json.loads(l)
            sc = [r[k] for k in ('sab', 'sba') if k in r] or [r['s']]
            d[(vocab[r['a']], vocab[r['b']])] = float(np.mean(sc))
    return d


def main():
    sdir = sys.argv[1]
    hdir = sys.argv[2] if len(sys.argv) > 2 else None
    emb = np.load(sdir + '/emb.npy').astype(np.float32)
    pl = json.load(open(sdir + '/platt.json'))
    a, b, y, t, sp, g = gold_arrays()
    src = Sources()
    rows = []
    # teacher on gold (v5, both orders)
    tg = np.load(HERE + '/teacher_gold.npz')
    allg = load_gold()
    ts = (tg['v5_ab'] + tg['v5_ba']) / 2
    gm = {(x[0], x[1]): ts[i] for i, x in enumerate(allg)}
    st = np.array([gm[(x[0], x[1])] for x in g])
    rows.append(report_row('teacher (Qwen3.5-9B few-shot)', st, y, t, sp))
    cos = (emb[a] * emb[b]).sum(1)
    sp_stu = 1 / (1 + np.exp(-(pl['a'] * cos + pl['b'])))
    rows.append(report_row('student (final, calibrated)', sp_stu, y, t, sp))
    for n in ('qw8', 'trbert', 'ft', 'wiki', 'dict', 'llm'):
        rows.append(report_row(n + ' alone', src.score(n, a, b), y, t, sp))
    out = ['# Eval (TEST = 70% of gold; threshold chosen on DEV 30%)\n',
           f'gold pairs: {len(y)} (dev {int((sp=="dev").sum())}, test {int((sp=="test").sum())})\n',
           '| method | TEST AUC | TEST acc @DEV-thr | DEV AUC | thr | look-alike reject | pos recall | AUC pos-vs-lookalike |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['name']} | {r['auc']:.4f} | {r['acc']:.4f} | {r['dev_auc']:.4f} | {r['thr']:.3f} | {r['look_rej']:.3f} | {r['pos_rec']:.3f} | {r['auc_look']:.4f} |")
    # by type
    out += ['\n## TEST AUC by pair type (student / teacher / qw8)\n', '| type | n | student | teacher | qw8 |', '|---|---|---|---|---|']
    q8 = src.score('qw8', a, b)
    te = sp == 'test'
    for ty in sorted(set(t)):
        m = te & (t == ty)
        if len(set(y[m])) < 2:
            out.append(f'| {ty} | {int(m.sum())} | (single class: mean student P {sp_stu[m].mean():.3f}, teacher {st[m].mean():.3f}, label {y[m].mean():.2f}) | | |')
            continue
        out.append(f'| {ty} | {int(m.sum())} | {auc(y[m], sp_stu[m]):.4f} | {auc(y[m], st[m]):.4f} | {auc(y[m], q8[m]):.4f} |')
    # held-out words
    if hdir:
        he = np.load(hdir + '/emb.npy').astype(np.float32)
        ho = np.array([is_heldout_word(w) for w in vocab])
        m = te & (ho[a] | ho[b])
        cs = (he[a] * he[b]).sum(1)
        out += ['\n## Held-out words (never seen in training; model trained with 10% of words excluded)\n',
                f'TEST gold pairs with a held-out word: {int(m.sum())}',
                f'- held-out-trained student AUC: {auc(y[m], cs[m]):.4f}; qw8 alone: {auc(y[m], q8[m]):.4f}; teacher: {auc(y[m], st[m]):.4f}; '
                f'final student (saw these words): {auc(y[m], cos[m]):.4f}']
        rk = ranking_eval(lambda i: he @ he[i], 'x')
        out.append(f"- ranking set with held-out-trained student: close mean rank {rk['close_mean_rank']:.0f}, far {rk['far_mean_rank']:.0f}")
    # ranking set
    out += [f'\n## Ranking set (gold/ranking.txt): rank of close vs far words among all {N} (1 = best)\n',
            '| scorer | close mean rank | close median | far mean rank | far median | close>far pair acc | targets with all close before all far (n) |', '|---|---|---|---|---|---|---|']
    E8 = src.emb['qw8']
    def q8row(i):
        r = np.full(N, -1.0, np.float32); r[:len(E8)] = E8 @ E8[i]; return r
    for nm, fn in (('rel (student)', lambda i: emb @ emb[i]), ('qw8', q8row)):
        r = ranking_eval(fn, nm)
        out.append(f"| {nm} | {r['close_mean_rank']:.0f} | {r['close_median']:.0f} | {r['far_mean_rank']:.0f} | {r['far_median']:.0f} | {r['pair_acc']:.3f} | {r['all_close_before_far']:.2f} ({r['n']}) |")
    # specific checks
    tev = load_teacher_eval()
    out += ['\n## Specific pairs\n', '| pair | want | student P | cosine | qw8 cos | teacher P |', '|---|---|---|---|---|---|']
    for lst, want in ((CHECK_REL, 'related'), (CHECK_UNREL, 'unrelated')):
        for x, z in lst:
            if x not in widx or z not in widx:
                out.append(f'| {x}–{z} | {want} | (not in vocab) | | | |'); continue
            i, j = widx[x], widx[z]
            c = float(emb[i] @ emb[j]); p = 1 / (1 + np.exp(-(pl['a'] * c + pl['b'])))
            qq = float(src.score('qw8', [i], [j])[0])
            tt = tev.get((x, z), tev.get((z, x)))
            out.append(f"| {x}–{z} | {want} | {p:.3f} | {c:.3f} | {qq:.3f} | {'' if tt is None else f'{tt:.3f}'} |")
    open(HERE + '/eval.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
