"""Teacher-label a pair file (resumable).
  python 08_label.py PAIRS.npy OUT.jsonl VARIANT ORDERS(both|one) [SRC.npy]
Each output line: {"a":i,"b":j,"s":mean score,"sab":..,"sba":..(both mode only),"src":bitmask}
"""
import json, os, sys, time
import numpy as np
from common import *
from teacher import Teacher


def main():
    pf, outf, variant, orders = sys.argv[1:5]
    srcf = sys.argv[5] if len(sys.argv) > 5 else None
    pairs = np.load(pf)
    src = np.load(srcf) if srcf else np.zeros(len(pairs), np.uint16)
    vocab = load_vocab()
    done = 0
    if os.path.exists(outf):
        with open(outf, encoding='utf-8') as f:
            for _ in f:
                done += 1
    print(f'pairs={len(pairs)} done={done}', flush=True)
    if done >= len(pairs):
        return
    T = Teacher()
    CH = 20000
    t0 = time.time(); n0 = done
    flip = np.random.default_rng(1).random(len(pairs)) < 0.5
    with open(outf, 'a', encoding='utf-8') as f:
        for s in range(done, len(pairs), CH):
            P = pairs[s:s + CH]
            fl = flip[s:s + CH]
            ab = [(vocab[b], vocab[a]) if x else (vocab[a], vocab[b]) for (a, b), x in zip(P, fl)]
            sab = T.score(ab, variant)
            if orders == 'both':
                sba = T.score([(y, x) for x, y in ab], variant)
                m = (sab + sba) / 2
            else:
                sba, m = None, sab
            for k, (a, b) in enumerate(P):
                r = {'a': int(a), 'b': int(b), 's': round(float(m[k]), 4), 'src': int(src[s + k])}
                if sba is not None:
                    r['sab'] = round(float(sab[k]), 4); r['sba'] = round(float(sba[k]), 4)
                f.write(json.dumps(r) + '\n')
            f.flush()
            d = s + len(P) - n0
            el = time.time() - t0
            print(f'{s+len(P)}/{len(pairs)} {el:.0f}s {d/el:.1f} pairs/s ETA {(len(pairs)-s-len(P))/(d/el)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
