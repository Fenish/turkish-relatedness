"""Command line:

  python -m turkish_relatedness TABLE_DIR çay fincan        -> 97
  python -m turkish_relatedness TABLE_DIR çay               -> the 10 most related words
  python -m turkish_relatedness TABLE_DIR çay -k 30

TABLE_DIR can also come from the TRREL_TABLE environment variable (then omit it).
"""
import argparse
import os
import sys

from .table import Table


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    env = os.environ.get('TRREL_TABLE')
    if env and (not argv or not os.path.isdir(argv[0])):
        argv.insert(0, env)
    p = argparse.ArgumentParser(prog='turkish_relatedness', description='Turkish word relatedness (percent)')
    p.add_argument('table', help='exported table directory')
    p.add_argument('words', nargs='+', help='one word (neighbors) or two words (pair percent)')
    p.add_argument('-k', type=int, default=10, help='number of neighbors (default 10)')
    a = p.parse_args(argv)
    t = Table(a.table)
    if len(a.words) == 1:
        w = a.words[0]
        if w not in t:
            print(f'"{w}" not in vocabulary', file=sys.stderr)
            return 1
        for n, pct in t.neighbors(w, a.k):
            print(f'{pct:3d}  {n}')
        return 0
    if len(a.words) != 2:
        p.error('give one or two words')
    x, y = a.words
    pct = t.relatedness(x, y)
    if pct is None:
        missing = [w for w in (x, y) if w not in t]
        print('not in vocabulary: ' + ', '.join(missing), file=sys.stderr)
        return 1
    print(f'{pct}\t{"related" if pct >= t.threshold else "unrelated"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
