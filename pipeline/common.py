"""Shared paths, vocabulary, gold sets and metrics for the pipeline scripts.

Layout (see config.toml):
  data/raw/    downloaded sources (00)
  data/work/   vocabulary, embeddings, association tables (01-05)
  data/work/rel/  pairs, teacher labels, student, final table (06-12)
  eval/gold/   hand-made gold sets (committed)
"""
import os, hashlib
import numpy as np

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def _load_cfg():
    with open(os.path.join(ROOT, 'pipeline', 'config.toml'), 'rb') as f:
        cfg = tomllib.load(f)
    for sec, vals in cfg.items():
        for k in vals:
            env = os.environ.get(f'TRREL_{sec}_{k}'.upper())
            if env is not None:
                vals[k] = type(vals[k])(env)
    return cfg


CFG = _load_cfg()


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


DATA = _abs(CFG['paths']['data'])
RAW = os.path.join(DATA, 'raw')
WORK = os.path.join(DATA, 'work')
GOLD = _abs(CFG['paths']['gold'])
# outputs of the relatedness steps (06-12)
HERE = REL = os.path.join(WORK, 'rel')
for _d in (RAW, WORK, REL):
    os.makedirs(_d, exist_ok=True)


def load_vocab():
    a = open(os.path.join(WORK, 'vocab.txt'), encoding='utf-8').read().split('\n')
    if a and a[-1] == '':
        a.pop()
    b = [l for l in open(os.path.join(WORK, 'vocab-extra.txt'), encoding='utf-8').read().split('\n') if l]
    return a + b


def n_embedded():
    """rows of vocab.txt (they have embeddings); vocab-extra rows follow them"""
    return sum(1 for l in open(os.path.join(WORK, 'vocab.txt'), encoding='utf-8') if l.strip())


def load_gold():
    """-> list of (a, b, label, type)"""
    out = []
    for i, l in enumerate(open(os.path.join(GOLD, 'pairs.tsv'), encoding='utf-8')):
        if i == 0 or not l.strip():
            continue
        p = l.rstrip('\n').split('\t')
        out.append((p[0], p[1], int(p[2]), p[3]))
    return out


def split_of(a, b):
    k = '\t'.join(sorted([a, b]))
    h = int(hashlib.md5(k.encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'dev' if h < 0.30 else 'test'


def load_ranking():
    out = []
    for l in open(os.path.join(GOLD, 'ranking.txt'), encoding='utf-8'):
        if l.startswith('#') or ':' not in l:
            continue
        s, rest = l.rstrip('\n').split(':', 1)
        c, f = rest.split('|')
        out.append((s.strip(), c.split(), f.split()))
    return out


def load_emb(name):
    dims = {'qw8': 4096, 'trbert': 768, 'ft': 300}
    a = np.fromfile(os.path.join(WORK, name + '.f32'), dtype=np.float32)
    return a.reshape(-1, dims[name])


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_thr(y, s):
    y = np.asarray(y); s = np.asarray(s)
    best = (0.5, 0)
    for t in np.unique(s):
        a = ((s >= t) == (y == 1)).mean()
        if a > best[1]:
            best = (float(t), float(a))
    return best


def is_heldout_word(w):
    return int(hashlib.md5(('ho:' + w).encode('utf-8')).hexdigest()[:8], 16) % 10 == 0


def banned_pairs(vocab):
    """index pairs never used for training: gold TEST + ranking-set close/far (evaluation-only)"""
    widx = {w: i for i, w in enumerate(vocab)}
    banned = set()
    for a, b, l, t in load_gold():
        if split_of(a, b) == 'test' and a in widx and b in widx:
            banned.add(tuple(sorted((widx[a], widx[b]))))
    for s, cl, fa in load_ranking():
        for w in cl + fa:
            if s in widx and w in widx:
                banned.add(tuple(sorted((widx[s], widx[w]))))
    return banned
