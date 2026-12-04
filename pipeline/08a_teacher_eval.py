"""Score all gold pairs (both orders) with each prompt variant; print DEV-only metrics; save everything to teacher_gold.npz"""
import sys, time, os
import numpy as np

from common import *
from teacher import Teacher, VARIANTS

def main():
    gold = load_gold()
    pairs = [(a, b) for a, b, l, t in gold]
    y = np.array([l for _, _, l, _ in gold])
    typ = np.array([t for *_, t in gold])
    dev = np.array([split_of(a, b) == 'dev' for a, b in pairs])
    variants = sys.argv[1:] or list(VARIANTS)
    T = Teacher()
    res = {}
    OUT = HERE + '/teacher_gold.npz'
    old = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    for v in variants:
        t0 = time.time()
        s_ab = T.score(pairs, v)
        s_ba = T.score([(b, a) for a, b in pairs], v)
        res[v + '_ab'], res[v + '_ba'] = s_ab, s_ba
        np.savez(OUT, **{**old, **res, 'y': y, 'dev': dev})
        print(f'{v}: {2*len(pairs)/(time.time()-t0):.1f} evals/s', flush=True)
        for name, s in (('ab', s_ab), ('ba', s_ba), ('mean', (s_ab + s_ba) / 2), ('max', np.maximum(s_ab, s_ba))):
            la = dev & ((y == 1) | (typ == 'lookalike'))
            ll = dev & ((y == 1) | (typ == 'loose'))
            print(f'{v} {name:5s} DEV auc={auc(y[dev], s[dev]):.4f} auc(pos vs lookalike)={auc(y[la], s[la]):.4f} '
                  f'auc(pos vs loose)={auc(y[ll], s[ll]):.4f}  [{time.time()-t0:.0f}s]', flush=True)



if __name__ == '__main__':
    main()
