"""Build rel-verified.npz (teacher-verified top-120 pairs, blended with student) and evaluate old vs new -> eval.md section 'verified'.
  python 11c_verify_merge.py [--partial]   (uses whatever is in verify_scores.txt; writes rel-verified.npz unless --partial-test)
Verified pair score = w*Tcal + (1-w)*S;  Tcal = Platt(logit(teacher P)) fitted on DEV gold; w chosen on DEV gold (AUC).
Unverified pairs keep the student P.  Final rows re-sorted descending.  rel.npz untouched."""
import json, os, sys, hashlib
import numpy as np
from common import *
import eval_sources as RE

N = len(load_vocab())
NE = n_embedded()
vocab, widx = RE.vocab, RE.widx
PARTIAL = '--partial-test' in sys.argv


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(x, y, it=200):
    a, b = 1.0, 0.0
    for _ in range(it):
        z = np.clip(a * x + b, -30, 30); p = 1 / (1 + np.exp(-z)); w = p * (1 - p) + 1e-9
        g = np.array([np.sum((p - y) * x), np.sum(p - y)])
        H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(H, g); a, b = a - d[0], b - d[1]
        if np.abs(d).max() < 1e-9:
            break
    return float(a), float(b)


def sig(z):
    return 1 / (1 + np.exp(-z))


def main():
    old = np.load(HERE + '/rel.npz'); ids, sc = old['ids'], old['score']
    vp = np.load(HERE + '/verify_pairs.npy')
    T = {}
    for i, l in enumerate(open(HERE + '/verify_scores.txt')):
        u, w = l.split(); T[int(vp[i, 0]) * N + int(vp[i, 1])] = (float(u) + float(w)) / 2
    print('verified pairs available', len(T), 'of', len(vp), flush=True)
    tk = np.fromiter(T.keys(), np.int64); tv = np.fromiter(T.values(), np.float64)
    o = np.argsort(tk); tk, tv = tk[o], tv[o]

    # gold arrays
    a, b, y, t, sp, g = RE.gold_arrays()
    tg = np.load(HERE + '/teacher_gold.npz'); allg = load_gold()
    tmap = {(x[0], x[1]): float((tg['v5_ab'][i] + tg['v5_ba'][i]) / 2) for i, x in enumerate(allg)}
    Tg = np.array([tmap[(x[0], x[1])] for x in g])
    emb = np.load(HERE + '/student/emb.npy').astype(np.float32); pl = json.load(open(HERE + '/student/platt.json'))
    Sg = sig(pl['a'] * (emb[a] * emb[b]).sum(1) + pl['b'])
    dev, test = sp == 'dev', sp == 'test'
    ca, cb = platt(logit(Tg[dev]), y[dev].astype(float))
    print('teacher platt (DEV)', ca, cb)
    Tc = lambda p: sig(ca * logit(p) + cb)
    best = None
    print('w  DEV auc  DEV acc  DEV logloss')
    for w in np.linspace(0, 1, 11):
        f = w * Tc(Tg) + (1 - w) * Sg
        ll = -np.mean(y[dev] * np.log(np.clip(f[dev], 1e-6, 1)) + (1 - y[dev]) * np.log(np.clip(1 - f[dev], 1e-6, 1)))
        au = auc(y[dev], f[dev]); thr, ac = best_thr(y[dev], f[dev])
        print(f'{w:.1f} {au:.4f} {ac:.4f} {ll:.4f}')
        if best is None or ll < best[0] - 1e-9:
            best = (ll, w)
    W = float(best[1]); print('chosen w (DEV logloss)', W, flush=True)

    # build
    rows = np.repeat(np.arange(N, dtype=np.int64), 300)
    kk = np.minimum(rows, ids.ravel().astype(np.int64)) * N + np.maximum(rows, ids.ravel().astype(np.int64))
    pos = np.searchsorted(tk, kk); pos[pos >= len(tk)] = 0
    ver = (tk[pos] == kk)
    tcal = Tc(tv[pos])
    new = np.where(ver, W * tcal + (1 - W) * sc.ravel(), sc.ravel()).astype(np.float32).reshape(N, 300)
    ver = ver.reshape(N, 300)

    # DEV-based choice: strictly keep verified above unverified (B) vs pure score merge (A), on DEV ranking targets
    def devsec(s):
        return int(hashlib.md5(('rk:' + s).encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.30
    def sort_rows(M, strict):
        key = -M - (ver * 10.0 if strict else 0)
        od = np.argsort(key, axis=1, kind='stable')
        return np.take_along_axis(ids, od, 1), np.take_along_axis(M, od, 1)
    rk_all = load_ranking()

    def rk_ranks(ids_, sc_, targets):
        cr, fr, pa, n = [], [], [], 0
        for s, cl, fa in targets:
            if s not in widx or widx[s] >= NE:
                continue
            row = ids_[widx[s]]; rk = {int(j): k + 1 for k, j in enumerate(row)}
            miss = (301 + N - 1) / 2
            c = [rk.get(widx[w], miss) for w in cl if w in widx and widx[w] < NE]
            f = [rk.get(widx[w], miss) for w in fa if w in widx and widx[w] < NE]
            if not c or not f:
                continue
            cr += c; fr += f; n += 1; pa.append(np.mean([[ci < fi for fi in f] for ci in c]))
        cr, fr = np.array(cr), np.array(fr)
        return dict(close=np.mean(cr), far=np.mean(fr), pair_acc=np.mean(pa), n=n, c50=np.mean(cr <= 50), f50=np.mean(fr <= 50), c300=np.mean(cr <= 300), f300=np.mean(fr <= 300))
    dev_sec = [x for x in rk_all if devsec(x[0])]; test_sec = [x for x in rk_all if not devsec(x[0])]
    resA = sort_rows(new, False); resB = sort_rows(new, True)
    hA = rk_ranks(resA[0], resA[1], dev_sec); hB = rk_ranks(resB[0], resB[1], dev_sec)
    print('DEV targets: A (merge)', hA, 'B (verified first)', hB)
    strict = hB['pair_acc'] > hA['pair_acc'] + 0.002
    print('strict ordering chosen:', strict, flush=True)
    nids, nsc = sort_rows(new, strict)
    if not PARTIAL:
        np.savez(HERE + '/rel-verified.npz', ids=nids.astype(np.int32), score=nsc.astype(np.float32))
    json.dump({'w': W, 'teacher_platt': [ca, cb], 'strict': bool(strict)}, open(HERE + '/verified.json', 'w'))

    # ---- evaluation (npz lookup, same method old/new; missing pair = 0)
    def lookup(ids_, sc_):
        out = np.zeros(len(a))
        for k, (x, z) in enumerate(zip(a, b)):
            for p, q in ((x, z), (z, x)):
                w_ = np.where(ids_[p] == q)[0]
                if len(w_):
                    out[k] = max(out[k], sc_[p][w_[0]])
        return out
    so, sn = lookup(ids, sc), lookup(nids, nsc)
    direct = W * Tc(Tg) + (1 - W) * Sg
    ho = np.array([is_heldout_word(w) for w in vocab])
    mh = test & (ho[a] | ho[b])
    R = {}
    for nm, s in (('old rel.npz (lookup)', so), ('verified (lookup)', sn), ('student direct', Sg), ('verified direct (blend on all gold)', direct)):
        R[nm] = RE.report_row(nm, s, y, t, sp)
    cov = lambda s: ((s > 0)[test]).mean()
    out = ['\n## verified (rel-verified.npz: teacher-verified top-120 neighbors, blended with student)\n',
           f'verified pairs used: {len(T)} of {len(vp)} (`verify_scores.txt`){" — PARTIAL RUN, test only" if PARTIAL else ""}. Teacher Platt on DEV gold: a={ca:.3f}, b={cb:.3f}. '
           f'Blend w={W:.1f} (final = w*Tcal + (1-w)*student for verified pairs; DEV logloss). Unverified pairs keep student P; strict verified-first ordering: {strict} (decided on DEV ranking targets: merge pair acc {hA["pair_acc"]:.3f} vs verified-first {hB["pair_acc"]:.3f}).\n',
           'Gold TEST (threshold on DEV). "lookup" = pair score read from the 300-neighbor lists (missing pair = 0, so recall is bounded by list coverage); "direct" = scored without list.\n',
           '| scorer | TEST acc | TEST AUC | look-alike reject | pos recall | AUC pos-vs-lookalike | thr | held-out-word AUC (n=%d) | TEST pairs listed |' % int(mh.sum()), '|---|---|---|---|---|---|---|---|---|']
    for nm, s in (('old rel.npz (lookup)', so), ('verified (lookup)', sn), ('student direct', Sg), ('verified direct (blend on all gold)', direct)):
        r = R[nm]
        out.append(f"| {nm} | {r['acc']:.4f} | {r['auc']:.4f} | {r['look_rej']:.3f} | {r['pos_rec']:.3f} | {r['auc_look']:.4f} | {r['thr']:.3f} | {auc(y[mh], s[mh]):.4f} | {cov(s):.3f} |")
    out += ['\n### Ranking set: close vs far (rank inside the 300-neighbor row; words not listed get the mean of the remaining ranks)\n',
            '| scorer | targets | close mean rank | far mean rank | close>far pair acc | close in top-50 | far in top-50 | close listed (≤300) | far listed (≤300) |', '|---|---|---|---|---|---|---|---|---|']
    for nm, (i_, s_) in (('old rel.npz', (ids, sc)), ('verified', (nids, nsc))):
        for part, sec in (('all', rk_all), ('DEV targets', dev_sec), ('TEST targets', test_sec)):
            h = rk_ranks(i_, s_, sec)
            out.append(f"| {nm} | {part} ({h['n']}) | {h['close']:.1f} | {h['far']:.1f} | {h['pair_acc']:.3f} | {h['c50']:.3f} | {h['f50']:.4f} | {h['c300']:.3f} | {h['f300']:.4f} |")
    # change statistics
    top20_old = ids[:, :20]; top20_new = nids[:, :20]
    ch = np.mean([len(set(top20_old[i]) - set(top20_new[i])) for i in range(0, N, 7)]) / 20
    out += ['\n### List changes\n', f'- verified fraction of the 300 slots: {ver.mean():.3f}']
    ids_old = ids[:, :10]; ps_old = np.zeros((N, 10)); ps_new = np.zeros((N, 10))
    for name, ids_, ps in (('old', ids, ps_old), ('new', nids, ps_new)):
        kk2 = np.minimum(np.repeat(np.arange(N)[:, None], 10, 1), ids_[:, :10]) * N + np.maximum(np.repeat(np.arange(N)[:, None], 10, 1), ids_[:, :10])
        p2 = np.searchsorted(tk, kk2.ravel()); p2[p2 >= len(tk)] = 0
        ok = tk[p2] == kk2.ravel(); vals = np.where(ok, tv[p2], np.nan).reshape(N, 10)
        ps[:] = vals
    out.append(f'- mean teacher P of the top-10 neighbors (verified pairs only): old order {np.nanmean(ps_old):.3f} -> new order {np.nanmean(ps_new):.3f}; '
               f'fraction of top-10 slots with teacher P<0.3: old {np.nanmean(ps_old < 0.3):.3f} -> new {np.nanmean(ps_new < 0.3):.3f}')
    out.append(f'- share of top-20 neighbors replaced: {ch:.3f}')
    txt = '\n'.join(out) + '\n'
    print(txt)
    if not PARTIAL:
        e = open(HERE + '/eval.md', encoding='utf-8').read()
        i = e.find('\n## verified')
        if i >= 0:
            e = e[:i]
        open(HERE + '/eval.md', 'w', encoding='utf-8').write(e.rstrip('\n') + '\n' + txt)


if __name__ == '__main__':
    main()
