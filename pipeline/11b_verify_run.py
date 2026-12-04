"""Resumable teacher verification of student top-120 pairs.
  nohup setsid python 11b_verify_run.py >> ../data/work/rel/verify.log 2>&1 &
Appends one line per pair to verify_scores.txt: "sab sba" (row k = verify_pairs.npy[k]; sab = vocab[a]->vocab[b], a<b).
Resume = just rerun (counts complete lines, drops a torn last line)."""
import os, sys, time
import numpy as np
from common import *
from teacher import Teacher

def main():
    CH = int(os.environ.get('VCH', '10000'))
    out = HERE + '/verify_scores.txt'
    pairs = np.load(HERE + '/verify_pairs.npy')
    known = np.load(HERE + '/verify_known.npy')
    vocab = load_vocab()
    M = len(pairs)
    done = 0
    if os.path.exists(out):
        raw = open(out, 'rb').read()
        cut = raw.rfind(b'\n') + 1
        if cut != len(raw):
            open(out, 'wb').write(raw[:cut])
        done = raw[:cut].count(b'\n')
    print(f'{time.strftime("%F %T")} pairs={M} done={done}', flush=True)
    if done >= M:
        print('DONE', flush=True)
        sys.exit(0)
    T = Teacher()
    t0 = time.time(); n0 = done
    with open(out, 'a') as f:
        for s in range(done, M, CH):
            P = pairs[s:s + CH]; Kn = known[s:s + CH]
            res = Kn.copy()
            todo = []
            for i, (a, b) in enumerate(P):
                if np.isnan(Kn[i, 0]):
                    todo.append((i, 0, vocab[a], vocab[b]))
                if np.isnan(Kn[i, 1]):
                    todo.append((i, 1, vocab[b], vocab[a]))
            if todo:
                sc = T.score([(x, y) for _, _, x, y in todo], 'v5')
                for (i, o, _, _), v in zip(todo, sc):
                    res[i, o] = v
            f.write(''.join(f'{r[0]:.4f} {r[1]:.4f}\n' for r in res))
            f.flush(); os.fsync(f.fileno())
            d = s + len(P) - n0; el = time.time() - t0
            print(f'{time.strftime("%F %T")} {s+len(P)}/{M} ({100*(s+len(P))/M:.1f}%) {el:.0f}s {d/el:.1f} pairs/s ETA {(M-s-len(P))/(d/el)/3600:.2f} h', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
