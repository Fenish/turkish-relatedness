"""Second look with a one-sentence rationale for accepted direct links whose words share their first letters
(gözleme/göz, boya/boy, pirzola/pirinç): the plain grade trusts spelling too much there.
Writes reason_scores.txt 'i\tj\tab\tba\twhy_ab' (15_direct_npz.py lets it override direct_scores.txt).
usage: python 14_reason_run.py [minGrade] [prefixLen]"""
import os
import sys
import time

import teacher as T
import reason as RR
from common import GOLD, REL, WORK  # noqa: F401

HERE = REL
MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.7
PRE = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CHUNK = 2000


def main():
    words = [l.rstrip('\n') for l in open(os.path.join(HERE, 'rel-words.txt'), encoding='utf-8')]
    todo = []
    for l in open(os.path.join(HERE, os.environ.get('IN', 'direct_scores.txt')), encoding='utf-8'):
        f = l.rstrip('\n').split('\t')
        if len(f) < 4:
            continue
        i, j = int(f[0]), int(f[1])
        a, b = words[i], words[j]
        if (float(f[2]) + float(f[3])) / 2 >= MIN and a[:PRE] == b[:PRE]:
            todo.append((i, j))
    out = os.path.join(HERE, os.environ.get('OUT', 'reason_scores.txt'))
    done = sum(1 for _ in open(out, encoding='utf-8')) if os.path.exists(out) else 0
    print(f"pairs {len(todo)} done {done}", flush=True)
    t = T.Teacher(gpu=float(os.environ.get('GPU', '0.87')))
    t0 = time.time()
    with open(out, 'a', encoding='utf-8') as f:
        for s in range(done, len(todo), CHUNK):
            part = todo[s:s + CHUNK]
            wp = [(words[i], words[j]) for i, j in part]
            d, why = RR.score_r(t, wp + [(b, a) for a, b in wp])
            m = len(part)
            f.write(''.join(f"{i}\t{j}\t{d[q]:.3f}\t{d[m + q]:.3f}\t{why[q].replace(chr(9), ' ')}\n" for q, (i, j) in enumerate(part)))
            f.flush()
            print(f"{s + m}/{len(todo)} {(s + m - done) / (time.time() - t0):.1f} pairs/s", flush=True)
    print("DONE", flush=True)


if __name__ == '__main__':
    main()
