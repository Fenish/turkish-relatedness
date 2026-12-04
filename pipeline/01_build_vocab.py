"""Builds the vocabulary: data/work/vocab.txt (words that get embeddings) + data/work/vocab-extra.txt (extra rows, e.g.
multi-word expressions, appended after vocab.txt; they have no embedding row).

  python 01_build_vocab.py [--blocklist FILE] [--extra FILE]

Rule (same as the original build): Turkish headword list ∩ fastText vocabulary, lower-case Turkish letters only,
2-16 letters, common only (fastText rank < fasttext_max_rank; past fasttext_common_rank the word must also be in the
top subtitle_max_rank of the subtitle frequency list), minus a blocklist (profanity etc.).

The released table was built from a vocabulary that was additionally cleaned by hand and by a person-name filter
(words that mostly occur in titles of people on Turkish Wikipedia), so this script gives a close, not identical, list.
The exact word list ships with the released table (words.txt).
"""
import gzip
import os
import re
import sys

from common import CFG, RAW, WORK

V = CFG['vocab']
LETTERS = re.compile(r'^[a-zçğıöşü]+$')


def arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def tr_lower(s):
    return s.replace('İ', 'i').replace('I', 'ı').lower()


def main():
    head = {tr_lower(l.strip()) for l in open(os.path.join(RAW, 'words.txt'), encoding='utf8') if l.strip()}
    sub = {}
    for i, l in enumerate(open(os.path.join(RAW, 'tr_full.txt'), encoding='utf8')):
        w = l.split(' ')[0]
        sub.setdefault(w, i + 1)
    block = set()
    if arg('--blocklist'):
        block = {l.strip() for l in open(arg('--blocklist'), encoding='utf8') if l.strip()}
    out, seen = [], set()
    with gzip.open(os.path.join(RAW, 'cc.tr.300.vec.gz'), 'rt', encoding='utf8', errors='replace') as f:
        next(f)
        for rank, l in enumerate(f):
            if rank >= V['fasttext_max_rank']:
                break
            w = l.split(' ', 1)[0]
            if w in seen or w not in head or w in block or not LETTERS.match(w):
                continue
            if not V['min_len'] <= len(w) <= V['max_len']:
                continue
            if rank >= V['fasttext_common_rank'] and sub.get(w, 1 << 30) > V['subtitle_max_rank']:
                continue
            seen.add(w)
            out.append(w)
    out.sort()
    open(os.path.join(WORK, 'vocab.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
    extra = []
    if arg('--extra'):
        extra = [l.strip() for l in open(arg('--extra'), encoding='utf8') if l.strip() and l.strip() not in seen]
    open(os.path.join(WORK, 'vocab-extra.txt'), 'w', encoding='utf8').write(''.join(w + '\n' for w in extra))
    print('vocab', len(out), 'extra', len(extra))


if __name__ == '__main__':
    main()
