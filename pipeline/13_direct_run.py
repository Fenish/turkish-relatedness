"""Grades every accepted top-K link of rel-verified.npz with the Turkish direct 0-3 prompt, both directions.
Resumable: output lines 'i\tj\tab\tba' in direct_scores.txt, pairs ordered by best rank so the strongest go first.
usage: python 13_direct_run.py [K]"""
import os
import sys
import time

import numpy as np

import teacher as T
import direct as RD
from common import GOLD, REL, WORK  # noqa: F401

HERE = REL
K = int(sys.argv[1]) if len(sys.argv) > 1 else 40
THR = 0.36426660418510437
CHUNK = 4000


def pairs():
    path = os.environ.get('PAIRS') or os.path.join(HERE, f'direct_pairs_k{K}.npy')
    if os.path.exists(path):
        return np.load(path)
    z = np.load(os.path.join(HERE, 'rel-verified.npz'))
    ids, sc = z['ids'], z['score']
    best = {}
    for i in range(len(ids)):
        for r in range(K):
            j = int(ids[i, r])
            if j < 0 or sc[i, r] < THR or j == i:
                continue
            key = (min(i, j), max(i, j))
            if r < best.get(key, K):
                best[key] = r
    p = np.array(sorted(best, key=lambda k: (best[k], k)), np.int32)
    np.save(path, p)
    return p


def main():
    words = [l.rstrip('\n') for l in open(os.path.join(HERE, 'rel-words.txt'), encoding='utf-8')]
    P = pairs()
    out = os.path.join(HERE, os.environ.get('OUT', 'direct_scores.txt'))
    done = 0
    if os.path.exists(out):
        with open(out, encoding='utf-8') as f:
            lines = f.read().split('\n')
        good = [l for l in lines if l.count('\t') == 3]
        done = len(good)
        with open(out, 'w', encoding='utf-8') as f:
            f.write(''.join(l + '\n' for l in good))
    print(f"pairs {len(P)} done {done}", flush=True)
    t = T.Teacher(gpu=float(os.environ.get('GPU', '0.87')))
    t0, n0 = time.time(), done
    with open(out, 'a', encoding='utf-8') as f:
        for s in range(done, len(P), CHUNK):
            part = P[s:s + CHUNK]
            wp = [(words[i], words[j]) for i, j in part]
            d = RD.score_d(t, wp + [(b, a) for a, b in wp])
            m = len(part)
            f.write(''.join(f"{i}\t{j}\t{d[q]:.3f}\t{d[m + q]:.3f}\n" for q, (i, j) in enumerate(part)))
            f.flush()
            n = s + m
            rate = (n - n0) / (time.time() - t0)
            print(f"{n}/{len(P)} {rate:.1f} pairs/s eta {(len(P) - n) / rate / 3600:.1f}h", flush=True)
    print("DONE", flush=True)


if __name__ == '__main__':
    main()
