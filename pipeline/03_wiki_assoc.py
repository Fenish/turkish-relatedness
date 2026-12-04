"""Turkish word-association table from trwiki co-occurrence.

  python 03_wiki_assoc.py count   # stream dump -> cooc_{adj,near,far}.npy + unigram.npy
  python 03_wiki_assoc.py score   # cooc -> wiki.npz + wiki-sample.txt
"""
import html
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import RAW, WORK

HERE = WORK
VOCAB = os.path.join(WORK, 'vocab.txt')
VOCAB_EXTRA = os.path.join(WORK, 'vocab-extra.txt')
DUMP = os.path.join(RAW, 'trwiki-latest-pages-articles.xml.bz2')
WIN = 8
NEAR = 4
TOPK = 150

STOP = set("""
ve bir bu da de ile için olarak olan çok daha gibi en ise ki ne o şu her kadar sonra önce ya veya hem ama fakat
ancak çünkü yani ayrıca bile hiç tüm bütün diğer başka bazı birçok pek göre karşı rağmen üzere dair değil
olan olarak olup olduğu olduğunu olmuş oldu olmak olması olmasına olmuştur olduğundan olur olsa olmayan
idi ise iken ki mi mı mu mü bunun buna bunu bunlar bunların bundan şöyle böyle onun ona onu onlar onların
ondan kendi kendisi kendine kendini biri birisi bir şey şey tarafından yaklaşık arasında içinde yer alan
almıştır almaktadır edilen edildi edilmiştir eden etti etmiştir etmektedir yapılan yaptı yapmıştır
bulunan bulunmaktadır bulunur vardır var yok ilk iki üç dört beş altı yedi sekiz dokuz on yüz milyon
adıyla isimli ait sahip hakkında itibaren boyunca kez sırasında dolayı nedeniyle the of and in a to is
""".split())

TR_LOWER = str.maketrans({'İ': 'i', 'I': 'ı', 'â': 'a', 'î': 'i', 'û': 'u', 'Â': 'a', 'Î': 'i', 'Û': 'u'})

PL = r'(?:lar|ler)'
POSS = (r'(?:ları|leri|ımız|imiz|umuz|ümüz|mız|miz|muz|müz|ınız|iniz|unuz|ünüz|nız|niz|nuz|nüz|'
        r'sı|si|su|sü|ım|im|um|üm|ın|in|un|ün|m|n|ı|i|u|ü)')
CASE = (r'(?:nın|nin|nun|nün|yın|yin|yun|yün|ın|in|un|ün|yı|yi|yu|yü|nı|ni|nu|nü|ı|i|u|ü|'
        r'ya|ye|na|ne|a|e|nda|nde|da|de|ta|te|ndan|nden|dan|den|tan|ten|yla|yle|la|le)')
COP = r'(?:dır|dir|dur|dür|tır|tir|tur|tür)'
SUFFIX_RE = re.compile(rf'^{PL}?{POSS}?{CASE}?(?:ki)?{COP}?(?:lar|ler)?$')
BACK = set('aıou')
FRONT = set('eiöü')
VOWELS = BACK | FRONT
SOFT = {'b': 'p', 'c': 'ç', 'd': 't', 'ğ': 'k', 'g': 'k'}
TOKEN_RE = re.compile(r"[a-zçğıöşü]+(?:['’][a-zçğıöşü]+)?")


def tr_lower(s):
    return s.translate(TR_LOWER).lower()


def load_vocab():
    words = [w.strip() for w in open(VOCAB, encoding='utf-8')]
    words += [w.strip() for w in open(VOCAB_EXTRA, encoding='utf-8') if w.strip()]
    w2i = {}
    for i, w in enumerate(words):
        w2i.setdefault(tr_lower(w), i)
    return words, w2i


def last_vowel(s):
    for ch in reversed(s):
        if ch in VOWELS:
            return ch
    return None


def harmony_ok(stem, rest):
    rv = [c for c in rest if c in VOWELS]
    if not rv:
        return True
    front = rv[0] in FRONT
    if any((c in FRONT) != front for c in rv):
        return False
    lv = last_vowel(stem)
    if lv is None:
        return True
    if (lv in FRONT) == front:
        return True
    # loanword exceptions: saati, kalbi, rolü, petrolü
    return len(stem) >= 4 and stem[-1] in 'lptk'


class Mapper:
    def __init__(self, w2i):
        self.w2i = w2i
        self.cache = {}

    def stem_id(self, stem, rest):
        w2i = self.w2i
        if rest[0] in VOWELS and len(stem) >= 3:
            c = stem[-1]
            if c in SOFT:
                s2 = stem[:-1] + SOFT[c]
                i = w2i.get(s2)
                if i is not None and harmony_ok(s2, rest):
                    return i
            # vowel drop: burnu->burun, ağzı->ağız, şehri->şehir
            if len(stem) >= 3 and stem[-1] not in VOWELS and stem[-2] not in VOWELS:
                for v in 'ıiuü':
                    s2 = stem[:-1] + v + stem[-1]
                    i = w2i.get(s2)
                    if i is not None and harmony_ok(s2, rest):
                        return i
        return None

    def __call__(self, tok):
        r = self.cache.get(tok)
        if r is not None:
            return r
        if tok in STOP:
            r = -2
        else:
            r = self.w2i.get(tok, -1)
            if r < 0:
                splits = [k for k in range(len(tok) - 1, 1, -1) if SUFFIX_RE.match(tok[k:])]
                for k in splits:
                    i = self.w2i.get(tok[:k])
                    if i is not None and harmony_ok(tok[:k], tok[k:]):
                        r = i
                        break
                else:
                    for k in splits:
                        i = self.stem_id(tok[:k], tok[k:])
                        if i is not None:
                            r = i
                            break
        if len(self.cache) < 4_000_000:
            self.cache[tok] = r
        return r


RE_COMMENT = re.compile(r'<!--.*?-->', re.S)
RE_REF = re.compile(r'<ref[^>/]*/>|<ref[^>]*>.*?</ref>', re.S | re.I)
RE_TPL = re.compile(r'\{\{[^{}]*\}\}')
RE_TABLE = re.compile(r'\{\|.*?\|\}', re.S)
RE_FILE = re.compile(r'\[\[(?:dosya|file|resim|image|kategori|category)\s*:[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]', re.I)
RE_LINK = re.compile(r'\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]')
RE_EXT = re.compile(r'\[https?://\S+\s*([^\]]*)\]')
RE_TAG = re.compile(r'<[^>]+>')
RE_MATH = re.compile(r'<(math|code|syntaxhighlight|gallery|timeline|score)[^>]*>.*?</\1>', re.S | re.I)


def clean(text):
    text = html.unescape(text)
    text = RE_COMMENT.sub(' ', text)
    text = RE_MATH.sub(' ', text)
    text = RE_REF.sub(' ', text)
    for _ in range(8):
        t2 = RE_TPL.sub(' ', text)
        if t2 == text:
            break
        text = t2
    text = RE_TABLE.sub(' ', text)
    text = RE_FILE.sub(' ', text)
    text = RE_LINK.sub(r'\1', text)
    text = RE_EXT.sub(r'\1', text)
    text = RE_TAG.sub(' ', text)
    out = []
    for line in text.split('\n'):
        line = line.strip()
        if not line or line[0] in '|!{}=' or line.startswith('[['):
            continue
        out.append(line.lstrip('*#:; ').replace("'''", '').replace("''", ''))
    return out


_mapper = None
V = None


def init_worker():
    global _mapper, V
    _, w2i = load_vocab()
    _mapper = Mapper(w2i)
    V = len(_)


def reduce_keys(keys):
    keys = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    u, c = np.unique(keys, return_counts=True)
    return u, c.astype(np.float32)


def process(pages):
    m = _mapper
    ids, pos, par = [], [], []
    p = 0
    for pi, text in enumerate(pages):
        for li, line in enumerate(clean(text)):
            pid = pi * 100000 + li
            for mt in TOKEN_RE.finditer(tr_lower(line)):
                tok = mt.group()
                q = tok.find("'")
                if q < 0:
                    q = tok.find('’')
                if q >= 0:
                    tok = tok[:q]
                p += 1
                r = m(tok)
                if r == -2:
                    continue
                ids.append(r)
                pos.append(p)
                par.append(pid)
            p += 50
    ids = np.array(ids, np.int64)
    pos = np.array(pos, np.int64)
    par = np.array(par, np.int64)
    uni = np.bincount(ids[ids >= 0], minlength=V)
    adj, near, far = [], [], []
    for d in range(1, WIN + 1):
        if len(ids) <= d:
            break
        a, b = ids[:-d], ids[d:]
        ok = (a >= 0) & (b >= 0) & (a != b) & (par[:-d] == par[d:])
        k = a[ok] * V + b[ok]
        if d == 1:
            isadj = (pos[1:] - pos[:-1] == 1)[ok]
            adj.append(k[isadj])
            near.append(k[~isadj])
        elif d <= NEAR:
            near.append(k)
        else:
            far.append(k)
    return uni, reduce_keys(adj), reduce_keys(near), reduce_keys(far), len(pages)


def page_batches(batch_pages=400):
    proc = subprocess.Popen(['bzip2', '-dc', DUMP], stdout=subprocess.PIPE, bufsize=1 << 22)
    f = proc.stdout
    batch, buf, intext, ns0 = [], [], False, True
    for raw in f:
        if not intext:
            if b'<ns>' in raw:
                ns0 = b'<ns>0</ns>' in raw
            i = raw.find(b'<text')
            if i < 0:
                continue
            j = raw.find(b'>', i)
            if raw[j - 1:j] == b'/':
                continue
            raw = raw[j + 1:]
            intext = True
            buf = []
        e = raw.find(b'</text>')
        if e >= 0:
            buf.append(raw[:e])
            intext = False
            t = b''.join(buf).decode('utf-8', 'replace')
            if ns0 and not t.lstrip()[:12].upper().startswith(('#YÖNLENDİRME', '#REDIRECT', '#YÖNLENDIRME')):
                batch.append(t)
                if len(batch) >= batch_pages:
                    yield batch
                    batch = []
        else:
            buf.append(raw)
    if batch:
        yield batch


def count():
    words, _ = load_vocab()
    n = len(words)
    mats = {k: np.zeros(n * n, np.float32) for k in ('adj', 'near', 'far')}
    uni = np.zeros(n, np.int64)
    t0 = time.time()
    pages = 0
    with Pool(7, initializer=init_worker) as pool:
        pending = []
        gen = page_batches()

        def drain(limit):
            nonlocal pages, uni
            while len(pending) > limit:
                res = pending.pop(0).get()
                u, *rest, npg = res
                uni += u
                for name, (keys, c) in zip(('adj', 'near', 'far'), rest):
                    mats[name][keys] += c
                pages += npg
                if pages % 20000 < npg:
                    print(f'{time.time() - t0:7.0f}s pages={pages} tokens={uni.sum()}', flush=True)

        for b in gen:
            pending.append(pool.apply_async(process, (b,)))
            drain(20)
        drain(0)
    for name, m in mats.items():
        np.save(os.path.join(HERE, f'cooc_{name}.npy'), m.reshape(n, n))
    np.save(os.path.join(HERE, 'unigram.npy'), uni)
    print(f'done {time.time() - t0:.0f}s pages={pages} tokens={uni.sum()}', flush=True)


PROBES = ('belgesel bozuk ağaç su plaj çay kahve hayvan kalp banka kayak kafa göz televizyon ördek flüt '
          'koltuk dolma kayısı şemsiye hastane futbol okul deniz ekmek').split()
PAIRS = [('belgesel', 'hayvan'), ('belgesel', 'doğa'), ('belgesel', 'film'), ('bozuk', 'para'),
         ('ağaç', 'meyve'), ('ağaç', 'yaprak'), ('ağaç', 'orman'), ('ağaç', 'su'), ('çay', 'kahve'),
         ('çay', 'bardak'), ('kahve', 'fincan'), ('kahve', 'çay'), ('plaj', 'kum'), ('plaj', 'deniz'),
         ('plaj', 'şort'), ('hayvan', 'et'), ('sulamak', 'su'), ('çizgi', 'film'), ('kalp', 'kan'),
         ('banka', 'para'), ('kayak', 'kar'), ('göz', 'gözlük'), ('televizyon', 'dizi'), ('ördek', 'kaz'),
         ('flüt', 'müzik'), ('koltuk', 'oturmak'), ('dolma', 'biber'), ('kayısı', 'meyve'),
         ('şemsiye', 'yağmur'), ('hastane', 'doktor'), ('futbol', 'top'), ('okul', 'öğrenci'),
         ('deniz', 'balık'), ('ekmek', 'un'), ('ekmek', 'fırın'), ('süt', 'inek'), ('arı', 'bal'),
         ('kitap', 'okumak'), ('kar', 'kış'), ('güneş', 'ay')]


def score(alpha=0.75, min_count=10.0, w_adj=2.0, w_near=1.0, w_far=0.6, beta=0.5, kc=20.0, gamma=2.0, out=True):
    words, w2i = load_vocab()
    n = len(words)
    M = np.load(os.path.join(HERE, 'cooc_adj.npy'), mmap_mode='r')
    C = w_adj * np.asarray(M, np.float32)
    C += w_near * np.load(os.path.join(HERE, 'cooc_near.npy'), mmap_mode='r')
    C += w_far * np.load(os.path.join(HERE, 'cooc_far.npy'), mmap_mode='r')
    C += C.T.copy()
    uni = np.load(os.path.join(HERE, 'unigram.npy'))
    row = C.sum(1, dtype=np.float64)
    col = C.sum(0, dtype=np.float64)
    total = row.sum()
    pc = col ** alpha
    pc /= pc.sum()
    pr = row / total
    pop = (np.log1p(col) / np.log1p(np.median(col[col > 0]))) ** gamma
    ids = np.full((n, TOPK), -1, np.int32)
    sc = np.zeros((n, TOPK), np.float32)
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        blk = C[s:e].astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            pmi = np.log(blk / total / (pr[s:e, None] * pc[None, :]))
        S = np.maximum(pmi, 0) * (1 - np.exp(-blk / kc)) ** beta * pop[None, :]
        S[blk < min_count] = 0
        S[np.arange(e - s), np.arange(s, e)] = 0
        S = np.nan_to_num(S, nan=0, posinf=0)
        top = np.argpartition(-S, TOPK, axis=1)[:, :TOPK]
        tv = np.take_along_axis(S, top, 1)
        o = np.argsort(-tv, 1)
        top = np.take_along_axis(top, o, 1)
        tv = np.take_along_axis(tv, o, 1)
        top[tv <= 0] = -1
        tv[tv <= 0] = 0
        ids[s:e] = top
        sc[s:e] = tv
    del C
    hits = []
    for a, b in PAIRS:
        if a not in w2i or b not in w2i:
            hits.append((a, b, None))
            continue
        r = np.where(ids[w2i[a]] == w2i[b])[0]
        hits.append((a, b, int(r[0]) + 1 if len(r) else None))
    lines = []
    for a, b, r in hits:
        lines.append(f'{a}->{b}: {r}')
    h10 = sum(1 for *_, r in hits if r and r <= 10)
    h25 = sum(1 for *_, r in hits if r and r <= 25)
    h150 = sum(1 for *_, r in hits if r)
    lines.append(f'hit@10={h10}/{len(hits)} hit@25={h25}/{len(hits)} hit@150={h150}/{len(hits)}')
    summary = '\n'.join(lines)
    if out:
        np.savez(os.path.join(HERE, 'wiki.npz'), ids=ids, score=sc, counts=uni)
        with open(os.path.join(HERE, 'wiki-words.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(words) + '\n')
        with open(os.path.join(HERE, 'wiki-sample.txt'), 'w', encoding='utf-8') as f:
            for w in PROBES:
                i = w2i.get(w)
                if i is None:
                    f.write(f'{w}: <not in vocab>\n')
                    continue
                assoc = [f'{words[j]}({sc[i, k]:.2f})' for k, j in enumerate(ids[i, :25]) if j >= 0]
                f.write(f'{w} [n={uni[i]}]: ' + ', '.join(assoc) + '\n')
            f.write('\n' + summary + '\n')
    print(summary.splitlines()[-1])
    return ids, sc


if __name__ == '__main__':
    if sys.argv[1] == 'count':
        count()
    elif sys.argv[1] == 'score':
        kw = {k: float(v) for k, v in (a.split('=') for a in sys.argv[2:])}
        score(**kw)
